"""Single utterance synthesis and warm latency benchmark."""

import argparse, time, os, sys
from pathlib import Path
import onnxruntime as ort
import numpy as np
import soundfile as sf
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--reference", default="models/default_voice.wav")
    parser.add_argument("--output", default="speech.wav")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if not args.text.strip() or args.runs < 1:
        parser.error("Provide text and at least one run")
    audio, sr = sf.read(args.reference, dtype="float32")
    if sr != 24000 or audio.ndim != 1:
        parser.error("Expected 24 kHz mono reference")
    if args.cuda:
        if os.name == "nt":
            bins = [
                str(p.resolve())
                for root in sys.path
                for p in Path(root).glob("nvidia/*/bin")
                if p.is_dir()
            ]
            os.environ["PATH"] = os.pathsep.join(bins + [os.environ["PATH"]])
        ort.preload_dlls(directory="")
    providers = ["CPUExecutionProvider"]
    if args.cuda:
        providers.insert(0, "CUDAExecutionProvider")
    ort.set_seed(42)
    o = ort.SessionOptions()
    o.intra_op_num_threads = 4

    def load(name):
        session = ort.InferenceSession(
            "models/" + name + ".onnx", o, providers=providers
        )
        if providers[0] not in session.get_providers():
            raise RuntimeError("Requested execution provider unavailable")
        session.disable_fallback()
        return session

    enc, emb, lm, dec = map(
        load, ["speech_encoder", "embed_tokens", "language_model_q4", "three"]
    )
    c, p, v, f = enc.run(None, {"audio_values": audio[None]})
    tok = Tokenizer.from_file("models/tokenizer.json")
    for i in range(args.runs):
        start = time.perf_counter()
        t = tok.encode(args.text)
        ids = np.array([t.ids], np.int64)
        pos = np.where(ids >= 6561, 0, np.arange(ids.size)[None] - 1)
        cache = {
            i.name: np.zeros((1, 16, 0, 64), "f")
            for i in lm.get_inputs()
            if "past" in i.name
        }
        seq = [6561]
        n = 0
        for j in range(500):
            x = emb.run(
                None,
                dict(
                    input_ids=ids, position_ids=pos, exaggeration=np.array([0.48], "f")
                ),
            )[0]
            if not j:
                x = np.concatenate([c, x], 1)
            n += x.shape[1]
            y, *kv = lm.run(
                None,
                dict(
                    inputs_embeds=x, attention_mask=np.ones((1, n), np.int64), **cache
                ),
            )
            cache = dict(zip(cache, kv))
            z = y[0, -1]
            z[seq] = np.where(z[seq] < 0, z[seq] * 1.2, z[seq] / 1.2)
            if j == 0:
                rng = np.random.default_rng(args.seed)
            top = z.argsort()[-32:]
            probs = np.exp((z[top] - z.max()) / 0.77)
            a = int(rng.choice(top, p=probs / probs.sum()))
            if a == 6562:
                break
            seq.append(a)
            ids = np.array([[a]], np.int64)
            pos = np.array([[j + 1]], np.int64)
        else:
            raise RuntimeError(
                "Token limit reached. Split the prompt into shorter phrases."
            )
        mid = time.perf_counter()
        w = dec.run(
            None,
            dict(
                speech_tokens=np.concatenate([p, np.array([seq[1:]], np.int64)], 1),
                speaker_embeddings=v,
                speaker_features=f,
            ),
        )[0].flatten()

        end = time.perf_counter()
        if not np.isfinite(w).all() or not np.any(w):
            raise RuntimeError("Invalid audio")
        print(
            f"run={i + 1} tokens={j} generation={mid - start:.3f}s decoder={end - mid:.3f}s total={end - start:.3f}s audio={len(w) / 24000:.3f}s"
        )
        if i == 0:
            sf.write(args.output, w * 0.91 / max(abs(w)), 24000)


if __name__ == "__main__":
    main()
