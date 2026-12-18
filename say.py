"""Single utterance synthesis and warm latency benchmark."""

import argparse

import numpy as np
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--reference", default="models/default_voice.wav")
    parser.add_argument("--output", default="speech.wav")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--decoder", choices=["three", "full"], default="three")
    parser.add_argument("--models", default="models", help="Folder of ONNX files, e.g. one with a fine-tuned language_model_q4.onnx")
    parser.add_argument("--generator", choices=["bound", "reference"], default="reference")
    parser.add_argument("--exaggeration", type=float, default=0.48)
    parser.add_argument("--temperature", type=float, default=0.77)
    args = parser.parse_args()
    if not args.text.strip() or args.runs < 1:
        parser.error("Provide text and at least one run")
    if not 0.0 <= args.exaggeration <= 2.0 or args.temperature <= 0:
        parser.error(
            "Exaggeration must be between 0 and 2 and temperature must be positive"
        )
    audio, sr = sf.read(args.reference, dtype="float32")
    if sr != 24000 or audio.ndim != 1:
        parser.error("Expected 24 kHz mono reference")

    from sayro_engine import SAMPLE_RATE, Engine

    engine = Engine(args.decoder, args.cuda, models=args.models, generator=args.generator)
    engine.condition(audio)
    for i in range(args.runs):
        s = engine.synthesize(args.text, args.seed, args.exaggeration, args.temperature)
        w = s.audio
        if not np.isfinite(w).all() or not np.any(w):
            raise RuntimeError("Invalid audio")
        print(
            f"run={i + 1} tokens={len(s.tokens)} generation={s.generation_s:.3f}s decoder={s.decoder_s:.3f}s total={s.total_s:.3f}s audio={s.audio_s:.3f}s"
        )
        if i == 0:
            sf.write(args.output, w * 0.91 / max(abs(w)), SAMPLE_RATE)


if __name__ == "__main__":
    main()
