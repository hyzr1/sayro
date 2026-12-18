"""Streaming benchmark (roadmap P2): first-audio latency, underruns, seams, cancellation.

Times run from text arrival (the call to Engine.stream) to each chunk being ready.
Example:
    python stream_bench.py --cuda --modes window phrase --label stream --save-audio stream-clips
"""

import argparse
import datetime
import json
import platform
import queue
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import sayro_bench as sb
from sayro_stream import SAMPLE_RATE, StreamConfig, playback

TARGET_P50, TARGET_P95 = 0.300, 0.500


def logspec(x, n=1024, hop=240):
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(x, np.float64), n)[::hop] * np.hanning(n)
    return np.log10(np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-8)


def spectral_distance(a, b):
    """Mean log-spectral distance in dB. The decoder samples noise, so compare spectra, not waveforms."""
    m = min(len(a), len(b))
    if m < 2048:
        return None
    A, B = logspec(a[:m]), logspec(b[:m])
    return float(np.mean(np.sqrt(np.mean((10 * (A - B)) ** 2, axis=1))))


def run_stream(engine, prompt, seed, args, config):
    tokens, chunks, ready = [], [], []
    t0 = time.perf_counter()
    for chunk in engine.stream(prompt["text"], seed, args.exaggeration, args.temperature,
                               config=config, tokens_out=tokens):
        ready.append(time.perf_counter() - t0)
        chunks.append(chunk)
    total = time.perf_counter() - t0
    return tokens, chunks, ready, total


def cancel_latency(engine, prompt, seed, args, config, after_s):
    """Cancel from another thread after the first chunk; time until the producer stops."""
    cancel, chunks, stamps = threading.Event(), queue.Queue(), []

    def produce():
        for chunk in engine.stream(prompt["text"], seed, args.exaggeration, args.temperature,
                                   cancel=cancel, config=config):
            stamps.append(time.perf_counter())
            chunks.put(chunk)
        chunks.put(None)

    worker = threading.Thread(target=produce, daemon=True)
    worker.start()
    if chunks.get() is None:
        worker.join()
        return {"latency_s": None, "chunks_after_cancel": 0, "finished_first": True}
    time.sleep(after_s)
    t0 = time.perf_counter()
    finished_first = not worker.is_alive()
    cancel.set()
    worker.join(timeout=30)
    latency = time.perf_counter() - t0
    return {
        "latency_s": None if finished_first else round(latency, 4),
        "chunks_after_cancel": sum(s > t0 for s in stamps),
        "finished_first": finished_first,
        "stopped": not worker.is_alive(),
    }


def summarize(records, mode):
    runs = [r for r in records if r.get("type") == "stream" and r["mode"] == mode and r["timed"]]
    ok = [r for r in runs if r["ok"]]
    first = [r["first_audio_s"] for r in ok]
    cancels = [r["latency_s"] for r in records if r.get("type") == "cancel" and r["mode"] == mode and r["latency_s"] is not None]
    dist = [r["spectral_distance_db"] for r in ok if r.get("spectral_distance_db") is not None]
    floor = [r["noise_floor_db"] for r in ok if r.get("noise_floor_db") is not None]
    p50, p95 = sb.percentile(first, 50), sb.percentile(first, 95)
    return {
        "type": "stream_summary",
        "mode": mode,
        "timed_runs": len(runs),
        "ok_runs": len(ok),
        "failed_prompts": sorted({r["prompt_id"] for r in runs if not r["ok"]}),
        "first_audio_s": {"p50": p50, "p95": p95},
        "underrun_runs": sum(r["underruns"] > 0 for r in ok),
        "stall_s_p50": sb.percentile([r["stall_s"] for r in ok], 50),
        "stall_s_max": max([r["stall_s"] for r in ok], default=None),
        "rtf_p50": sb.percentile([r["total_s"] / r["audio_s"] for r in ok if r["audio_s"]], 50),
        "chunks_p50": sb.percentile([r["chunks"] for r in ok], 50),
        "spectral_distance_db_p50": sb.percentile(dist, 50),
        "noise_floor_db_p50": sb.percentile(floor, 50),
        "cancel_latency_s": {"p50": sb.percentile(cancels, 50), "max": max(cancels, default=None)},
        "chunks_after_cancel": sum(r["chunks_after_cancel"] for r in records
                                   if r.get("type") == "cancel" and r["mode"] == mode),
        "meets_target": bool(ok) and p50 < TARGET_P50 and p95 < TARGET_P95
        and not any(r["underruns"] for r in ok) and len(ok) == len(runs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", default="benchmarks/prompts.jsonl")
    parser.add_argument("--reference", default="models/default_voice.wav")
    parser.add_argument("--reference-id")
    parser.add_argument("--label", default="stream")
    parser.add_argument("--output")
    parser.add_argument("--decoder", choices=["three", "full"], default="three")
    parser.add_argument("--models", default="models", help="Folder of ONNX files, e.g. one with a fine-tuned language_model_q4.onnx")
    parser.add_argument("--generator", choices=["bound", "reference"], default="reference")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--modes", nargs="+", choices=["window", "phrase"], default=["window", "phrase"])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--exaggeration", type=float, default=0.48)
    parser.add_argument("--temperature", type=float, default=0.77)
    defaults = StreamConfig()
    parser.add_argument("--first-tokens", type=int, default=defaults.first_tokens)
    parser.add_argument("--chunk-tokens", type=int, default=defaults.chunk_tokens)
    parser.add_argument("--holdback-tokens", type=int, default=defaults.holdback_tokens)
    parser.add_argument("--context-tokens", type=int, default=defaults.context_tokens)
    parser.add_argument("--fade-ms", type=float, default=defaults.fade_ms)
    parser.add_argument("--prompt-tokens", type=int, default=defaults.prompt_tokens,
                        help="Reference prompt tokens for the decoder (0 = all)")
    parser.add_argument("--prebuffer-ms", type=float, default=0.0, help="Player buffer before playback starts")
    parser.add_argument("--cancel-after-ms", type=float, default=100.0)
    parser.add_argument("--no-quality", action="store_true", help="Skip offline comparison decodes")
    parser.add_argument("--only", nargs="+", metavar="ID")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--save-audio", metavar="DIR")
    args = parser.parse_args()

    prompts = sb.load_prompts(args.prompts)
    if args.only:
        prompts = [p for p in prompts if p["id"] in args.only]
    if args.limit:
        prompts = prompts[: args.limit]
    if not prompts:
        parser.error("No prompts selected")
    reference, rate = sf.read(args.reference, dtype="float32")
    if rate != SAMPLE_RATE or reference.ndim != 1:
        parser.error("Expected 24 kHz mono reference")
    configs = {
        mode: StreamConfig(
            mode=mode,
            first_tokens=args.first_tokens,
            chunk_tokens=args.chunk_tokens,
            holdback_tokens=args.holdback_tokens,
            context_tokens=args.context_tokens,
            fade_ms=args.fade_ms,
            prompt_tokens=args.prompt_tokens or None,
        )
        for mode in args.modes
    }
    started = datetime.datetime.now(datetime.timezone.utc)
    output = Path(args.output or f"results/{args.label}-{started:%Y%m%dT%H%M%SZ}.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.save_audio:
        Path(args.save_audio).mkdir(parents=True, exist_ok=True)

    import onnxruntime as ort
    from bench import cpu_name, git_state, gpu_name
    from sayro_engine import Engine

    engine = Engine(args.decoder, args.cuda, models=args.models, threads=args.threads, generator=args.generator)
    engine.condition(reference)
    reference_sha = sb.sha256_file(args.reference)
    records = []
    with output.open("w", encoding="utf-8") as stream:

        def emit(record):
            records.append(record)
            stream.write(json.dumps(record) + "\n")
            stream.flush()

        emit({
            "type": "meta",
            "label": args.label,
            "started": started.isoformat(timespec="seconds"),
            "git": git_state(),
            "hardware": {"platform": platform.platform(), "cpu": cpu_name(), "gpu": gpu_name(0) if args.cuda else None},
            "runtime": {"python": platform.python_version(), "onnxruntime": ort.__version__, "providers": engine.providers},
            "config": {
                "decoder": args.decoder, "generator": args.generator, "cuda": args.cuda, "threads": args.threads,
                "seed": args.seed, "exaggeration": args.exaggeration, "temperature": args.temperature,
                "reference_id": args.reference_id or reference_sha, "reference_sha256": reference_sha,
                "prompts_sha256": sb.sha256_file(args.prompts), "prebuffer_ms": args.prebuffer_ms,
                "streams": {m: c.as_dict() for m, c in configs.items()},
            },
        })

        for prompt in prompts:
            seed = prompt.get("seed", args.seed)
            for mode, config in configs.items():
                for k in range(args.warmup + args.runs):
                    timed = k >= args.warmup
                    record = {"type": "stream", "prompt_id": prompt["id"], "mode": mode, "index": k, "timed": timed}
                    try:
                        tokens, chunks, ready, total = run_stream(engine, prompt, seed, args, config)
                    except Exception as error:
                        record.update(ok=False, errors=[repr(error)])
                        emit(record)
                        print(f"{prompt['id']:13} {mode:6} FAILED {error!r}")
                        continue
                    audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
                    play = playback(ready, [len(c) / SAMPLE_RATE for c in chunks], args.prebuffer_ms / 1000)
                    checks = sb.check_audio(audio, prompt["text"])
                    record.update(
                        ok=not checks["errors"],
                        errors=checks["errors"],
                        warnings=checks["warnings"],
                        tokens=len(tokens),
                        chunks=len(chunks),
                        chunk_s=[round(len(c) / SAMPLE_RATE, 3) for c in chunks],
                        ready_s=[round(r, 4) for r in ready],
                        first_audio_s=round(play["first_audio_s"], 4) if ready else None,
                        underruns=play["underruns"],
                        stall_s=round(play["stall_s"], 4),
                        max_stall_s=round(play["max_stall_s"], 4),
                        total_s=round(total, 4),
                        audio_s=round(len(audio) / SAMPLE_RATE, 4),
                    )
                    if timed and k == args.warmup and record["ok"]:
                        if not args.no_quality:
                            offline = engine.decode(tokens)
                            record["spectral_distance_db"] = round(spectral_distance(audio, offline) or 0, 2)
                            record["noise_floor_db"] = round(spectral_distance(engine.decode(tokens), offline) or 0, 2)
                        if args.save_audio:
                            sf.write(f"{args.save_audio}/{prompt['id']}.{mode}.wav", audio * 0.91 / max(np.abs(audio).max(), 1e-6), SAMPLE_RATE)
                    emit(record)
                    stage = "run" if timed else "warmup"
                    quality = ""
                    if "spectral_distance_db" in record:
                        quality = f" lsd={record['spectral_distance_db']:.1f}dB (floor {record['noise_floor_db']:.1f})"
                    print(
                        f"{prompt['id']:13} {mode:6} {stage:6} first={record['first_audio_s']:.3f}s chunks={record['chunks']:2} "
                        f"underruns={record['underruns']} stall={record['stall_s']:.2f}s total={record['total_s']:.2f}s "
                        f"audio={record['audio_s']:.2f}s{quality} {' '.join(record['errors'] + record['warnings'])}"
                    )
                result = cancel_latency(engine, prompt, seed, args, config, args.cancel_after_ms / 1000)
                emit({"type": "cancel", "prompt_id": prompt["id"], "mode": mode, **result})

        summaries = [summarize(records, mode) for mode in configs]
        for s in summaries:
            emit(s)

    print(f"\nresults {output}")
    for s in summaries:
        f = s["first_audio_s"]
        fmt = lambda v: "-" if v is None else f"{v:.3f}s"  # noqa: E731
        print(
            f"{s['mode']:6} first audio p50 {fmt(f['p50'])} p95 {fmt(f['p95'])} | underrun runs {s['underrun_runs']}/{s['ok_runs']} "
            f"| rtf {s['rtf_p50']:.2f} | cancel max {fmt(s['cancel_latency_s']['max'])} "
            f"| lsd {s['spectral_distance_db_p50']} vs floor {s['noise_floor_db_p50']} "
            f"| target {'MET' if s['meets_target'] else 'not met'}"
        )


if __name__ == "__main__":
    main()
