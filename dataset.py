"""Check a dialogue dataset manifest and split it by session (roadmap P3).

Each manifest line is one utterance from authorized recordings:
    {"session_id": "s01", "speaker_id": "agent-1", "audio": "data/s01/0001.wav",
     "text": "Yeah, so, um, what time works?", "consent_id": "form-2026-014"}
Optional: "start_s" and "end_s" to cut the utterance from a longer file.

    python dataset.py check data/manifest.jsonl
    python dataset.py split data/manifest.jsonl --holdout 0.15 --out data/splits

Whole sessions go to one split, so held-out scores are never on calls the model
trained on. Every utterance needs a consent_id; the tool cannot verify consent
itself, only that each line names one.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf

import sayro_bench as sb

REQUIRED = ("session_id", "speaker_id", "audio", "text", "consent_id")
MIN_S, MAX_S = 0.5, 20.0


def check(manifest):
    """Return (rows, problems, stats). Paths resolve relative to the manifest."""
    manifest = Path(manifest)
    rows = sb.read_jsonl(manifest)
    problems = []
    stats = {"utterances": 0, "seconds": 0.0, "sessions": set(), "speakers": defaultdict(float), "rates": set()}
    for number, row in enumerate(rows, 1):
        where = f"line {number}"
        missing = [k for k in REQUIRED if not str(row.get(k, "")).strip()]
        if missing:
            problems.append(f"{where}: missing {', '.join(missing)}")
            continue
        path = (manifest.parent / row["audio"]).resolve()
        try:
            info = sf.info(str(path))
        except Exception:
            problems.append(f"{where}: cannot read {row['audio']}")
            continue
        start = float(row.get("start_s", 0.0))
        end = float(row.get("end_s", info.duration))
        if not 0 <= start < end <= info.duration + 1e-3:
            problems.append(f"{where}: bad start/end for a {info.duration:.2f} s file")
            continue
        duration = end - start
        if info.channels != 1:
            problems.append(f"{where}: {info.channels} channels; split speakers into mono files")
        if info.samplerate < 16000:
            problems.append(f"{where}: {info.samplerate} Hz is below the 16 kHz the speech tokenizer needs")
        if not MIN_S <= duration <= MAX_S:
            problems.append(f"{where}: {duration:.2f} s is outside {MIN_S}-{MAX_S} s")
        stats["utterances"] += 1
        stats["seconds"] += duration
        stats["sessions"].add(row["session_id"])
        stats["speakers"][row["speaker_id"]] += duration
        stats["rates"].add(info.samplerate)
    stats["sessions"] = len(stats["sessions"])
    stats["speakers"] = {k: round(v, 1) for k, v in sorted(stats["speakers"].items())}
    stats["rates"] = sorted(stats["rates"])
    stats["seconds"] = round(stats["seconds"], 1)
    return rows, problems, stats


def split(rows, holdout=0.15, seed=0):
    """Assign whole sessions to train or heldout, aiming for holdout share of audio rows."""
    sessions = defaultdict(list)
    for row in rows:
        sessions[row["session_id"]].append(row)
    if len(sessions) < 2:
        raise ValueError("Need at least two sessions to hold one out")
    order = sorted(sessions)
    random.Random(seed).shuffle(order)
    target = max(1, round(holdout * len(rows)))
    held, count = set(), 0
    for session in order:
        if count >= target or len(held) == len(order) - 1:
            break
        held.add(session)
        count += len(sessions[session])
    train = [r for s in order if s not in held for r in sessions[s]]
    heldout = [r for s in order if s in held for r in sessions[s]]
    return train, heldout


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check")
    c.add_argument("manifest")
    s = sub.add_parser("split")
    s.add_argument("manifest")
    s.add_argument("--holdout", type=float, default=0.15)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    args = parser.parse_args()

    rows, problems, stats = check(args.manifest)
    print(f"{stats['utterances']} usable utterances, {stats['seconds'] / 3600:.2f} h, "
          f"{stats['sessions']} sessions, sample rates {stats['rates']}")
    for speaker, seconds in stats["speakers"].items():
        print(f"  {speaker}: {seconds / 60:.1f} min")
    for line in problems:
        print(f"PROBLEM {line}")
    if problems:
        sys.exit(1)
    if args.command == "split":
        if not 0 < args.holdout < 1:
            parser.error("--holdout must be between 0 and 1")
        train, heldout = split(rows, args.holdout, args.seed)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, part in (("train", train), ("heldout", heldout)):
            with (out / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
                for row in part:
                    # Keep audio paths valid from the new location.
                    row = dict(row, audio=str((Path(args.manifest).parent / row["audio"]).resolve()))
                    stream.write(json.dumps(row) + "\n")
        held_sessions = sorted({r["session_id"] for r in heldout})
        print(f"train {len(train)} utterances, heldout {len(heldout)} from sessions {', '.join(held_sessions)}")


if __name__ == "__main__":
    main()
