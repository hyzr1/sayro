"""Reproducible latency and output-quality benchmark. Writes one JSONL file per run.

Example:
    python bench.py --cuda --reference voice.wav --reference-id quiet-v1 --label control
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import sayro_bench as sb


def command(args, timeout=10):
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_name():
    if sys.platform == "darwin":
        name = command(["sysctl", "-n", "machdep.cpu.brand_string"])
    elif sys.platform.startswith("linux"):
        try:
            name = next(
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            )
        except (OSError, StopIteration):
            name = None
    else:
        name = command(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
        )
    return name or platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER")


def gpu_name(index):
    return command(
        [
            "nvidia-smi",
            f"--id={index}",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ]
    )


def git_state():
    commit = command(["git", "rev-parse", "--short", "HEAD"])
    if commit is None:
        return None
    return {"commit": commit, "dirty": bool(command(["git", "status", "--porcelain"]))}


class VramMonitor:
    """Peak device memory from nvidia-smi samples. Includes other processes on the GPU."""

    def __init__(self, index=0, interval_ms=100):
        self.index, self.interval = index, interval_ms
        self.proc = self.thread = self.baseline = self.peak = None

    def _query(self):
        out = command(
            ["nvidia-smi", f"--id={self.index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        )
        return float(out.splitlines()[0]) if out else None

    def start(self):
        self.baseline = self.peak = self._query()
        if self.baseline is None:
            return self
        self.proc = subprocess.Popen(
            [
                "nvidia-smi",
                f"--id={self.index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                f"--loop-ms={self.interval}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.peak = max(self.peak, float(line.strip()))
            except ValueError:
                pass

    def stop(self):
        if self.proc:
            self.proc.terminate()
            self.proc.wait(timeout=5)
            self.thread.join(timeout=5)
        if self.baseline is None:
            return None
        return {
            "type": "vram",
            "gpu_index": self.index,
            "baseline_mb": self.baseline,
            "peak_mb": self.peak,
            "added_mb": self.peak - self.baseline,
            "interval_ms": self.interval,
            "note": "Device-wide nvidia-smi samples; other processes on a shared GPU are included.",
        }


def save_wav(path, audio, rate):
    peak = float(np.max(np.abs(audio))) or 1.0
    sf.write(path, audio * 0.91 / peak, rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", default="benchmarks/prompts.jsonl")
    parser.add_argument("--reference", default="models/default_voice.wav")
    parser.add_argument(
        "--reference-id",
        help="Short name for the reference, logged instead of its path (default: file hash)",
    )
    parser.add_argument("--label", default="run", help="Name for this configuration, e.g. control")
    parser.add_argument("--output", help="JSONL path (default: results/<label>-<time>.jsonl)")
    parser.add_argument("--decoder", choices=["three", "full"], default="three")
    parser.add_argument("--models", default="models", help="Folder of ONNX files, e.g. one with a fine-tuned language_model_q4.onnx")
    parser.add_argument(
        "--generator", choices=["bound", "reference"], default="reference",
        help="Token loop: bound keeps the KV cache on device; reference is the original control",
    )
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--gpu-index", type=int, default=0, help="nvidia-smi index for VRAM sampling")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1, help="Untimed runs per prompt")
    parser.add_argument("--runs", type=int, default=3, help="Timed runs per prompt")
    parser.add_argument(
        "--decoder-runs", type=int, default=3,
        help="Extra decoder-only runs per prompt on fixed tokens (0 to skip)",
    )
    parser.add_argument("--seed", type=int, default=41, help="Used for prompts without their own seed")
    parser.add_argument("--exaggeration", type=float, default=0.48)
    parser.add_argument("--temperature", type=float, default=0.77)
    parser.add_argument("--only", nargs="+", metavar="ID", help="Run only these prompt ids")
    parser.add_argument("--limit", type=int, help="Run only the first N prompts")
    parser.add_argument("--save-audio", metavar="DIR", help="Write the first timed take of each prompt")
    parser.add_argument("--telephone", action="store_true", help="With --save-audio, also write 8 kHz copies")
    parser.add_argument("--save-tokens", metavar="NPZ", help="Write first-take speech tokens for decoder A/B tests")
    parser.add_argument("--allow-failures", action="store_true", help="Exit 0 even if checks fail")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0 or args.decoder_runs < 0:
        parser.error("Need at least one timed run and non-negative warmup and decoder runs")
    if not 0.0 <= args.exaggeration <= 2.0 or args.temperature <= 0:
        parser.error("Exaggeration must be between 0 and 2 and temperature must be positive")

    prompts = sb.load_prompts(args.prompts)
    if args.only:
        unknown = set(args.only) - {p["id"] for p in prompts}
        if unknown:
            parser.error(f"Unknown prompt ids: {', '.join(sorted(unknown))}")
        prompts = [p for p in prompts if p["id"] in args.only]
    if args.limit:
        prompts = prompts[: args.limit]

    reference, rate = sf.read(args.reference, dtype="float32")
    if rate != sb.SAMPLE_RATE or reference.ndim != 1:
        parser.error("Expected 24 kHz mono reference")
    reference_sha = sb.sha256_file(args.reference)

    started = datetime.datetime.now(datetime.timezone.utc)
    output = Path(args.output or f"results/{args.label}-{started:%Y%m%dT%H%M%SZ}.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.save_audio:
        Path(args.save_audio).mkdir(parents=True, exist_ok=True)

    import onnxruntime as ort
    from sayro_engine import Engine, TokenLimitError

    vram = VramMonitor(args.gpu_index).start() if args.cuda else None
    t0 = time.perf_counter()
    engine = Engine(args.decoder, args.cuda, models=args.models, threads=args.threads, generator=args.generator)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    engine.condition(reference)
    condition_s = time.perf_counter() - t0

    records = []
    with output.open("w", encoding="utf-8") as stream:

        def emit(record):
            records.append(record)
            stream.write(json.dumps(record) + "\n")
            stream.flush()

        emit(
            {
                "type": "meta",
                "label": args.label,
                "started": started.isoformat(timespec="seconds"),
                "git": git_state(),
                "hardware": {
                    "platform": platform.platform(),
                    "cpu": cpu_name(),
                    "cpu_count": os.cpu_count(),
                    "gpu": gpu_name(args.gpu_index) if args.cuda else None,
                },
                "runtime": {
                    "python": platform.python_version(),
                    "onnxruntime": ort.__version__,
                    "numpy": np.__version__,
                    "providers": engine.providers,
                },
                "config": {
                    "decoder": args.decoder,
                    "models": args.models,
                    "language_model_sha256": sb.sha256_file(str(Path(args.models) / "language_model_q4.onnx_data")),
                    "generator": args.generator,
                    "cuda": args.cuda,
                    "threads": args.threads,
                    "seed": args.seed,
                    "exaggeration": args.exaggeration,
                    "temperature": args.temperature,
                    "warmup": args.warmup,
                    "runs": args.runs,
                    "decoder_runs": args.decoder_runs,
                    "reference_id": args.reference_id or reference_sha,
                    "reference_sha256": reference_sha,
                    "prompts_file": Path(args.prompts).as_posix(),
                    "prompts_sha256": sb.sha256_file(args.prompts),
                    "prompt_ids": [p["id"] for p in prompts],
                },
            }
        )

        def synthesize(prompt):
            return engine.synthesize(
                prompt["text"], prompt.get("seed", args.seed), args.exaggeration, args.temperature
            )

        # Cold start: model load + reference encoding + the first synthesis in a fresh process.
        first = synthesize(prompts[0])
        emit(
            {
                "type": "cold",
                "prompt_id": prompts[0]["id"],
                "load_s": round(load_s, 4),
                "condition_s": round(condition_s, 4),
                "first_total_s": round(first.total_s, 4),
                "cold_start_s": round(load_s + condition_s + first.total_s, 4),
            }
        )
        print(f"cold start {load_s + condition_s + first.total_s:.2f}s (load {load_s:.2f}s)")

        saved_tokens = {}
        for prompt in prompts:
            pid, seed = prompt["id"], prompt.get("seed", args.seed)
            fixed_tokens = None
            for k in range(args.warmup + args.runs):
                timed = k >= args.warmup
                record = {
                    "type": "run",
                    "prompt_id": pid,
                    "category": prompt["category"],
                    "index": k,
                    "timed": timed,
                    "seed": seed,
                }
                try:
                    s = synthesize(prompt)
                except TokenLimitError:
                    record.update(ok=False, checks={"errors": ["token_limit"], "warnings": []})
                except Exception as error:  # keep the remaining prompts running
                    record.update(ok=False, checks={"errors": [f"exception: {error!r}"], "warnings": []})
                else:
                    checks = sb.check_audio(s.audio, prompt["text"])
                    record.update(
                        tokens=len(s.tokens),
                        tokens_sha=sb.tokens_digest(s.tokens),
                        generation_s=round(s.generation_s, 4),
                        decoder_s=round(s.decoder_s, 4),
                        total_s=round(s.total_s, 4),
                        audio_s=round(s.audio_s, 4),
                        rtf=round(s.total_s / s.audio_s, 4) if s.audio_s else None,
                        tokens_per_s=round(len(s.tokens) / s.generation_s, 2) if s.generation_s else None,
                        checks=checks,
                        ok=not checks["errors"],
                    )
                    if timed and record["ok"] and fixed_tokens is None:
                        fixed_tokens = s.tokens
                        saved_tokens[pid] = np.array(s.tokens, np.int64)
                        if args.save_audio:
                            base = Path(args.save_audio) / pid
                            save_wav(f"{base}.wav", s.audio, sb.SAMPLE_RATE)
                            if args.telephone:
                                save_wav(f"{base}.8k.wav", sb.telephone(s.audio), sb.TELEPHONE_RATE)
                emit(record)
                stage = f"run {k - args.warmup + 1}" if timed else f"warmup {k + 1}"
                if record["ok"]:
                    note = " ".join(record["checks"]["warnings"])
                    print(
                        f"{pid:13} {stage:9} tokens={record['tokens']:3} gen={record['generation_s']:.3f}s "
                        f"dec={record['decoder_s']:.3f}s total={record['total_s']:.3f}s "
                        f"audio={record['audio_s']:.2f}s rtf={record['rtf']:.2f} {note}"
                    )
                else:
                    print(f"{pid:13} {stage:9} FAILED {' '.join(record['checks']['errors'])}")

            # Decoder-only timing on fixed tokens isolates decoder changes from sampling.
            if args.decoder_runs and fixed_tokens is not None:
                engine.decode(fixed_tokens)
                times = []
                for _ in range(args.decoder_runs):
                    t0 = time.perf_counter()
                    engine.decode(fixed_tokens)
                    times.append(round(time.perf_counter() - t0, 4))
                emit({"type": "decoder_fixed", "prompt_id": pid, "tokens": len(fixed_tokens), "times_s": times})

        if vram:
            usage = vram.stop()
            if usage:
                emit(usage)
        summary = sb.summarize(records)
        emit(summary)

    if args.save_tokens and saved_tokens:
        np.savez(args.save_tokens, **saved_tokens)

    t, g, d = summary["total_s"], summary["generation_s"], summary["decoder_s"]
    print()
    print(f"results    {output}")
    print(f"runs       {summary['ok_timed_runs']}/{summary['timed_runs']} timed runs passed checks")
    if t["p50"] is not None:
        print(f"total      p50 {t['p50']:.3f}s  p95 {t['p95']:.3f}s")
        print(f"generation p50 {g['p50']:.3f}s  p95 {g['p95']:.3f}s  ({summary['tokens_per_s_p50']} tokens/s)")
        print(f"decoder    p50 {d['p50']:.3f}s  p95 {d['p95']:.3f}s")
        print(f"rtf        p50 {summary['rtf']['p50']:.3f}  p95 {summary['rtf']['p95']:.3f}")
    print(f"cold start {summary['cold_start_s']:.2f}s")
    if summary["peak_vram_mb"] is not None:
        print(f"VRAM       peak {summary['peak_vram_mb']:.0f} MB (+{summary['added_vram_mb']:.0f} MB)")
    if summary["nondeterministic_prompts"]:
        print(f"note       tokens varied between runs: {', '.join(summary['nondeterministic_prompts'])}")
    if summary["failed_prompts"]:
        print(f"FAILED     {', '.join(summary['failed_prompts'])}")
        if not args.allow_failures:
            sys.exit(1)


if __name__ == "__main__":
    main()
