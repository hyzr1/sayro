"""Turn the AMI Meeting Corpus into a dataset.py manifest for train_lora.py.

    python prepare_ami.py PARQUET_DIR ANNOTATION_DIR --out data/ami

PARQUET_DIR     headset ("ihm") parquet files from huggingface.co/datasets/edinburghcstr/ami
ANNOTATION_DIR  the unpacked ami_public_manual_1.6.2.zip from groups.inf.ed.ac.uk/ami

The parquet transcripts are upper case without punctuation, so the text comes from
the manual annotations, which also mark laughs ([laughter] in Chatterbox's
tokenizer). Only native English speakers with clean audio are kept.

AMI is CC BY 4.0: credit the AMI Corpus if you release anything trained on it. Its
2004 consent form speaks of research, so get legal advice before commercial use.
Needs pyarrow and soundfile.
"""

import argparse
import collections
import difflib
import io
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CONSENT_ID = "AMI-consent-2004-v1.1-CC-BY-4.0"
BAD_SOUNDS = {"cough", "sneeze", "throat clearing"}


def normalized(text):
    return re.sub(r"[^a-z' ]", " ", text.lower().replace("_", " ").replace("-", " ")).split()


def load_words(path):
    """[(start, end, kind, text)] for one speaker's channel, in order."""
    items = []
    for e in ET.parse(path).getroot():
        start, end = e.get("starttime"), e.get("endtime")
        if start is None or end is None:
            continue
        if e.tag == "w":
            kind = "punc" if e.get("punc") else "trunc" if e.get("trunc") else "word"
            items.append((float(start), float(end), kind, (e.text or "").strip()))
        elif e.tag == "vocalsound":
            items.append((float(start), float(end), "sound", e.get("type") or "other"))
        elif e.tag in ("gap", "transformerror"):
            items.append((float(start), float(end), "gap", ""))
    return items


def build_text(items, begin, end):
    """(text, problem). Text is cased and punctuated, with [laughter] where the speaker laughs."""
    out = []
    for s, e, kind, text in items:
        if not begin - 0.02 <= (s + e) / 2 <= end + 0.02:
            continue
        if kind in ("trunc", "gap") or (kind == "sound" and text in BAD_SOUNDS):
            return "", kind if kind != "sound" else text
        if kind == "sound":
            if text == "laugh" and (not out or out[-1] != "[laughter]"):
                out.append("[laughter]")
        elif kind == "punc":
            if out and out[-1] != "[laughter]":
                out[-1] += text
        elif text:
            out.append(re.sub(r"_", "", text))
    text = " ".join(out).strip()
    words = text.replace("[laughter]", "").strip()
    if words:
        i = text.index(words[0])
        text = text[:i] + text[i].upper() + text[i + 1:]
        if words[-1].isalnum():
            j = text.rindex(words[-1]) + 1
            text = text[:j] + "." + text[j:]
        elif words[-1] == ",":
            j = text.rindex(",")
            text = text[:j] + "." + text[j + 1:]
    return text, None


def measure(x, sr):
    n = int(sr * 0.03)
    frames = x[: len(x) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((frames**2).mean(1)) + 1e-7)
    return float(np.percentile(db, 90) - np.percentile(db, 5)), float(np.abs(x).max())


def convert(job):
    import pyarrow.parquet as pq
    import soundfile as sf

    path, words_dir, out, args = job
    drops, rows, agents, cache = collections.Counter(), [], {}, {}
    table = pq.ParquetFile(path)
    columns = ["meeting_id", "audio_id", "text", "begin_time", "end_time", "speaker_id"]
    meta = table.read(columns=columns).to_pylist()

    def channel(meeting, agent):
        if (meeting, agent) not in cache:
            f = Path(words_dir) / f"{meeting}.{agent}.words.xml"
            cache[meeting, agent] = load_words(f) if f.exists() else []
        return cache[meeting, agent]

    # Which annotation channel is each speaker? The one whose words match best.
    by_speaker = collections.defaultdict(list)
    for r in meta:
        if r["speaker_id"][2] == "E" and len(r["text"].split()) >= 5:
            by_speaker[r["meeting_id"], r["speaker_id"]].append(r)
    for key, rs in by_speaker.items():
        def score(agent, rs=rs, meeting=key[0]):
            got = [difflib.SequenceMatcher(None, normalized(r["text"]), normalized(
                build_text([i for i in channel(meeting, agent) if i[2] in ("word", "trunc") and r["begin_time"] - 1 < i[0] < r["end_time"] + 1],
                           r["begin_time"], r["end_time"])[0])).ratio() for r in rs[:25]]
            return float(np.mean(got))
        agents[key] = max("ABCDE", key=score)

    index = 0
    for group in range(table.num_row_groups):
        for r in table.read_row_group(group).to_pylist():
            index += 1
            if r["speaker_id"][2] != "E":
                drops["not a native English speaker"] += 1
                continue
            dur = r["end_time"] - r["begin_time"]
            if not args["min_s"] <= dur <= args["max_s"]:
                drops["too short or long"] += 1
                continue
            key = (r["meeting_id"], r["speaker_id"])
            if key not in agents:
                drops["no matching annotation"] += 1
                continue
            items = [i for i in channel(key[0], agents[key]) if r["begin_time"] - 1 < i[0] < r["end_time"] + 1]
            text, problem = build_text(items, r["begin_time"], r["end_time"])
            if problem:
                drops[f"contains {problem}"] += 1
                continue
            want, have = normalized(r["text"]), normalized(text.replace("[laughter]", ""))
            laughs = "[laughter]" in text
            if len(have) < (2 if laughs else 4):
                drops["too few words"] += 1
                continue
            if difflib.SequenceMatcher(None, want, have).ratio() < 0.9:
                drops["transcripts disagree"] += 1
                continue
            if not (0.5 if laughs else 1.2) <= len(have) / dur <= 6.5:
                drops["odd speaking rate"] += 1
                continue
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            x = x.mean(1)
            snr, peak = measure(x, sr)
            if snr < args["min_snr"] or not 0.03 < peak < 0.985:
                drops["noisy, quiet or clipped"] += 1
                continue
            name = f"{r['speaker_id']}_{Path(path).stem.split('-')[1]}_{index:05d}.wav"
            sf.write(Path(out) / "wav" / name, x * (0.7 / peak), sr, subtype="PCM_16")
            rows.append(dict(session_id=r["meeting_id"], speaker_id=r["speaker_id"], audio=str(Path(out) / "wav" / name),
                             text=text, consent_id=CONSENT_ID, duration=round(len(x) / sr, 2)))
    return rows, drops


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parquet")
    p.add_argument("annotations")
    p.add_argument("--out", default="data/ami")
    p.add_argument("--min-s", type=float, default=1.2)
    p.add_argument("--max-s", type=float, default=15.0)
    p.add_argument("--min-snr", type=float, default=28.0, help="Speech-to-background gap in dB")
    p.add_argument("--min-speaker-s", type=float, default=90.0, help="Drop speakers with less audio than this")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    out = Path(args.out).resolve()  # absolute, so dataset.py and train_lora.py agree on the paths
    (out / "wav").mkdir(parents=True, exist_ok=True)
    limits = dict(min_s=args.min_s, max_s=args.max_s, min_snr=args.min_snr)
    jobs = [(str(f), str(Path(args.annotations) / "words"), str(out), limits) for f in sorted(Path(args.parquet).glob("*.parquet"))]
    if not jobs:
        raise SystemExit(f"No parquet files in {args.parquet}")
    rows, drops = [], collections.Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for r, d in pool.map(convert, jobs):
            rows += r
            drops += d
    seconds = collections.Counter()
    for r in rows:
        seconds[r["speaker_id"]] += r["duration"]
    kept = [r for r in rows if seconds[r["speaker_id"]] >= args.min_speaker_s]
    drops["speaker with too little audio"] = len(rows) - len(kept)
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    total = sum(r["duration"] for r in kept)
    laughs = sum("[laughter]" in r["text"] for r in kept)
    print(f"kept {len(kept)} utterances, {total / 3600:.2f} h, {len({r['speaker_id'] for r in kept})} speakers, "
          f"{len({r['session_id'] for r in kept})} meetings, {laughs} with laughter")
    print("dropped:", dict(drops.most_common()))


if __name__ == "__main__":
    main()
