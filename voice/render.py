"""Render the same speech tokens through full and streaming decoders."""

from pathlib import Path
import argparse
import numpy as np
import soundfile as sf
from sayro_engine import DECODERS
from smooth import Smooth
from sayro_stream import StreamConfig


def read(path):
    x, s = sf.read(path, dtype="float32")
    if (
        s != 24000
        or x.ndim != 1
        or len(x) < 24000
        or not np.isfinite(x).all()
        or np.max(abs(x)) < 0.001
    ):
        raise ValueError("Provide a non-silent mono 24 kHz WAV of at least one second")
    return x


def main():
    a = argparse.ArgumentParser()
    a.add_argument("reference", type=Path)
    a.add_argument("text")
    a.add_argument("--decoder-reference", type=Path)
    a.add_argument("--cuda", action="store_true")
    a.add_argument("--smooth", action="store_true")
    a.add_argument("--cache", action="store_true")
    args = a.parse_args()
    root = Path(__file__).resolve().parent
    DECODERS["soft"] = "half3"
    e = Smooth(
        decoder="soft" if args.smooth else "full",
        models=root.parent / "models",
        cuda=args.cuda,
    )
    e.condition(read(args.reference))
    conditioning = e.cond[0]
    if args.decoder_reference:
        e.condition(read(args.decoder_reference))
        e.cond = (conditioning, *e.cond[1:])
    if args.cache:
        np.savez(
            root / "voice.npz",
            **dict(zip(("conditioning", "prompt", "embedding", "features"), e.cond)),
        )
        for k in ["intro", "ack", "stop"]:
            (root / "soft_cache" / (k + ".wav")).unlink(missing_ok=True)
    if args.smooth:
        cfg = StreamConfig(
            first_tokens=14,
            chunk_tokens=19,
            holdback_tokens=4,
            prompt_tokens=80,
            context_tokens=24,
        )
        w = np.concatenate(list(e.stream(args.text, 66, 0.4, 0.75, config=cfg)))
    else:
        w = e.synthesize(args.text, 66, 0.4, 0.75).audio
    if not np.isfinite(w).all():
        raise ValueError("Invalid audio")
    sf.write(
        "smooth.wav" if args.smooth else "full.wav",
        w * min(0.94 / max(1e-8, max(abs(w))), 0.073 / max(1e-8, np.std(w))),
        24000,
    )


if __name__ == "__main__":
    main()
