"""Rank-16 LoRA on Chatterbox's T3 speech transformer (roadmap P3). S3Gen stays frozen.

Needs the PyTorch checkpoint (ResembleAI/chatterbox) and packages from
requirements-train.txt, in a separate environment from the ONNX demo.

    python train_lora.py prepare data/splits/train.jsonl data/splits/heldout.jsonl --ckpt CKPT --out data/prepared
    python train_lora.py train data/prepared --ckpt CKPT --out runs/lora1 --steps 2000
    python train_lora.py merge runs/lora1/best --ckpt CKPT --out runs/lora1/merged

Manifests come from `dataset.py split`. `prepare` turns each utterance into text
tokens and S3 speech tokens once. Each speaker is conditioned on one reference
utterance (their longest training clip, or --reference), so training matches
inference, where Sayro always speaks from a fixed reference.

The library's T3.loss scores each speech position against its own input token
and passes logits in the wrong layout for cross_entropy, so this script uses
its own shifted next-token loss on speech tokens only.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

S3_SR = 16000
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_audio(row, sr=S3_SR):
    audio, rate = sf.read(row["audio"], dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(1)
    start = int(float(row.get("start_s", 0)) * rate)
    end = int(float(row["end_s"]) * rate) if "end_s" in row else len(audio)
    return librosa.resample(audio[start:end], orig_sr=rate, target_sr=sr)


def load_t3(ckpt, device):
    from safetensors.torch import load_file

    from chatterbox.models.t3 import T3

    t3 = T3()
    state = load_file(Path(ckpt) / "t3_cfg.safetensors")
    if "model" in state:
        state = state["model"][0]
    t3.load_state_dict(state)
    return t3.to(device)


# ---------------------------------------------------------------- prepare


def prepare(args):
    from safetensors.torch import load_file

    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.tokenizers import EnTokenizer
    from chatterbox.models.voice_encoder import VoiceEncoder
    from chatterbox.tts import punc_norm

    ckpt, out = Path(args.ckpt), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s3gen = S3Gen()
    s3gen.load_state_dict(load_file(ckpt / "s3gen.safetensors"), strict=False)
    s3gen.eval()
    ve = VoiceEncoder()
    ve.load_state_dict(load_file(ckpt / "ve.safetensors"))
    ve.eval()
    text_tok = EnTokenizer(str(ckpt / "tokenizer.json"))
    plen = 150  # T3Config.speech_cond_prompt_len

    def speech_tokens(wav, max_len=None):
        with torch.inference_mode():
            tokens, lens = s3gen.tokenizer.forward([wav], max_len=max_len)
        return tokens[0, : lens[0]].long()

    splits = {name: [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
              for name, path in (("train", args.train), ("heldout", args.heldout))}

    # One reference per speaker: --reference for everyone, else their longest training clip.
    references = {}
    if args.reference:
        wav = librosa.load(args.reference, sr=S3_SR)[0]
        references = {None: wav}
    else:
        for row in splits["train"]:
            wav = load_audio(row)
            best = references.get(row["speaker_id"])
            if best is None or len(wav) > len(best[1]):
                references[row["speaker_id"]] = (row, wav)
        references = {k: v[1] for k, v in references.items()}
    conds = {}
    for speaker, wav in references.items():
        emb = torch.from_numpy(ve.embeds_from_wavs([wav], sample_rate=S3_SR)).mean(0, keepdim=True)
        conds[speaker] = {"speaker_emb": emb.float(), "prompt": speech_tokens(wav[: 6 * S3_SR], plen)}

    for name, rows in splits.items():
        items, skipped = [], 0
        for row in rows:
            cond = conds.get(None if args.reference else row["speaker_id"])
            if cond is None:
                skipped += 1  # held-out speaker with no training reference
                continue
            text = text_tok.text_to_tokens(punc_norm(row["text"]))[0].long()
            speech = speech_tokens(load_audio(row))
            if len(speech) < 2:
                skipped += 1
                continue
            items.append({"text": text, "speech": speech, **cond, "session_id": row["session_id"]})
        torch.save(items, out / f"{name}.pt")
        print(f"{name}: {len(items)} utterances, {sum(len(i['speech']) for i in items) / 25 / 60:.1f} min of speech tokens"
              + (f", {skipped} skipped" if skipped else ""))


# ---------------------------------------------------------------- loss


def utterance_loss(t3, item, device, exaggeration=0.5):
    """Next-token cross-entropy over the speech tokens of one utterance."""
    from chatterbox.models.t3.modules.cond_enc import T3Cond

    hp = t3.hp
    text = torch.cat([torch.tensor([hp.start_text_token]), item["text"], torch.tensor([hp.stop_text_token])])
    speech = torch.cat([torch.tensor([hp.start_speech_token]), item["speech"], torch.tensor([hp.stop_speech_token])])
    cond = T3Cond(
        speaker_emb=item["speaker_emb"].to(device),
        cond_prompt_speech_tokens=item["prompt"][None].to(device),
        emotion_adv=exaggeration * torch.ones(1, 1, 1, device=device),
    )
    embeds, len_cond = t3.prepare_input_embeds(
        t3_cond=cond, text_tokens=text[None].to(device), speech_tokens=speech[None].to(device)
    )
    hidden = t3.tfmr(inputs_embeds=embeds, use_cache=False, return_dict=True).last_hidden_state
    start = len_cond + len(text)
    logits = t3.speech_head(hidden[:, start : start + len(speech) - 1])
    return F.cross_entropy(logits[0].float(), speech[1:].to(device))


def evaluate(t3, items, device):
    t3.eval()
    with torch.no_grad():
        losses = [utterance_loss(t3, item, device).item() for item in items]
    t3.train()
    return float(np.mean(losses)) if losses else None


# ---------------------------------------------------------------- train


def train(args):
    from peft import LoraConfig, get_peft_model

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    data = Path(args.data)
    train_items = torch.load(data / "train.pt", weights_only=False)
    held_items = torch.load(data / "heldout.pt", weights_only=False)
    if not train_items:
        raise SystemExit("No training utterances")

    t3 = load_t3(args.ckpt, device)
    for p in t3.parameters():
        p.requires_grad_(False)
    t3.tfmr = get_peft_model(t3.tfmr, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=TARGET_MODULES,
    ))
    trainable = [p for p in t3.parameters() if p.requires_grad]
    print(f"device {device}, trainable {sum(p.numel() for p in trainable) / 1e6:.2f}M of "
          f"{sum(p.numel() for p in t3.parameters()) / 1e6:.0f}M parameters")
    t3.train()

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    warmup = max(1, int(0.05 * args.steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
    )
    use_amp = device == "cuda" and args.bf16
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("a", encoding="utf-8")

    base = evaluate(t3, held_items, device)
    best = base
    print(f"step 0 heldout loss {base}")
    log.write(json.dumps({"step": 0, "heldout_loss": base}) + "\n")
    order, cursor, t0 = [], 0, time.time()
    for step in range(1, args.steps + 1):
        total = 0.0
        for _ in range(args.accumulate):
            if cursor >= len(order):
                order, cursor = random.sample(range(len(train_items)), len(train_items)), 0
            item = train_items[order[cursor]]
            cursor += 1
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = utterance_loss(t3, item, device) / args.accumulate
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        record = {"step": step, "train_loss": round(total, 4), "lr": schedule.get_last_lr()[0]}
        if step % args.eval_every == 0 or step == args.steps:
            held = evaluate(t3, held_items, device)
            record["heldout_loss"] = held
            if held is not None and (best is None or held < best):
                best = held
                t3.tfmr.save_pretrained(out / "best")
            t3.tfmr.save_pretrained(out / "last")
        log.write(json.dumps(record) + "\n")
        log.flush()
        if step % args.print_every == 0 or "heldout_loss" in record:
            extra = f" heldout {record['heldout_loss']:.4f}" if record.get("heldout_loss") is not None else ""
            print(f"step {step} train {total:.4f}{extra} ({(time.time() - t0) / step:.1f}s/step)")
    print(f"heldout loss {base} -> best {best}. Adapter in {out / 'best'}")


# ---------------------------------------------------------------- merge


def merge(args):
    from peft import PeftModel
    from safetensors.torch import save_file

    t3 = load_t3(args.ckpt, "cpu")
    t3.tfmr = PeftModel.from_pretrained(t3.tfmr, args.adapter).merge_and_unload()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.contiguous() for k, v in t3.state_dict().items()}
    original = load_t3(args.ckpt, "cpu").state_dict()
    if set(state) != set(original):
        raise SystemExit("Merged keys differ from the original checkpoint")
    changed = sum(not torch.equal(state[k], original[k]) for k in state)
    save_file(state, out / "t3_cfg.safetensors")
    print(f"merged checkpoint in {out / 't3_cfg.safetensors'} ({changed} tensors changed)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("train")
    p.add_argument("heldout")
    p.add_argument("--ckpt", required=True, help="Folder with t3_cfg, s3gen, ve safetensors and tokenizer.json")
    p.add_argument("--out", required=True)
    p.add_argument("--reference", help="Condition every utterance on this clip instead of per-speaker references")
    t = sub.add_parser("train")
    t.add_argument("data")
    t.add_argument("--ckpt", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--accumulate", type=int, default=8, help="Utterances per optimizer step")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=int, default=32)
    t.add_argument("--dropout", type=float, default=0.05)
    t.add_argument("--eval-every", type=int, default=100)
    t.add_argument("--print-every", type=int, default=10)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device")
    t.add_argument("--no-bf16", dest="bf16", action="store_false")
    m = sub.add_parser("merge")
    m.add_argument("adapter")
    m.add_argument("--ckpt", required=True)
    m.add_argument("--out", required=True)
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "merge": merge}[args.command](args)


if __name__ == "__main__":
    main()
