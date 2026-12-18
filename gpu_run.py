"""Run every GPU benchmark in one go and zip the results to send back.

    python gpu_run.py            # full run on the NVIDIA GPU, about 25 minutes
    python gpu_run.py --quick    # 3 prompts, a few minutes, to check the setup first

It checks the setup (Python, onnxruntime-gpu, CUDA, models), downloads and
builds the models if they are missing, then runs:

  1. bench.py with the original token loop (control)
  2. bench.py with the bound token loop (candidate)
  3. compare.py control vs candidate (P1 gate: 25% faster generation)
  4. stream_bench.py, window and phrase streaming (P2 gate: first audio < 300 ms)
  5. speculative.py study (P4: real GPU verify and draft costs)

A failing step is recorded and the run carries on. Everything goes into
results/gpu-run-<time>/ with a SUMMARY.md, and then into one zip file.
Close other GPU programs first: they slow the timings and inflate VRAM.
"""

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
REQUIRED = ["speech_encoder.onnx", "embed_tokens.onnx", "language_model_q4.onnx", "conditional_decoder.onnx",
            "three.onnx", "default_voice.wav", "tokenizer.json"]
# Windows' own desktop processes always appear in nvidia-smi and use little GPU time.
WINDOWS_GPU_PROCESSES = {"dwm.exe", "explorer.exe", "ShellExperienceHost.exe", "StartMenuExperienceHost.exe",
                         "SearchHost.exe", "TextInputHost.exe", "LockApp.exe"}


def say(message=""):
    print(message, flush=True)


def stamp():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M")


# ---------------------------------------------------------------- setup checks


def nvidia_smi(*query):
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *query], capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def check_setup(cuda):
    """Return (problems, notes, environment). Problems stop the run."""
    problems, notes = [], []
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor()}
    if sys.version_info < (3, 11):
        problems.append(f"Python {env['python']} is too old; download.py needs 3.11 or newer.")
    try:
        import onnxruntime as ort
    except ImportError:
        problems.append("onnxruntime is not installed. See README.md for the install.")
        return problems, notes, env
    env["onnxruntime"] = ort.__version__
    env["providers_available"] = ort.get_available_providers()
    if cuda:
        gpu = nvidia_smi("--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader")
        env["gpu"] = gpu
        if gpu is None:
            problems.append("nvidia-smi was not found or failed. Install or update the NVIDIA driver.")
        if "CUDAExecutionProvider" not in env["providers_available"]:
            problems.append('onnxruntime has no CUDA support. In a fresh environment run: '
                            'python -m pip install -r requirements.txt "onnxruntime-gpu[cuda,cudnn]==1.23.2"')
        apps = nvidia_smi("--query-compute-apps=process_name", "--format=csv,noheader") or ""
        others = sorted({Path(a.strip()).name for a in apps.splitlines() if a.strip()} - WINDOWS_GPU_PROCESSES)
        if others:
            notes.append("Close these if you can; programs using the GPU slow the timings: " + ", ".join(others))
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    if free_gb < 5:
        notes.append(f"Only {free_gb:.1f} GB free disk; the models need about 3 GB.")
    return problems, notes, env


def cuda_works():
    """A real CUDA session, since providers can be listed while the CUDA libraries are missing."""
    sys.path.insert(0, str(ROOT))
    import onnxruntime as ort

    from sayro_engine import _enable_cuda_dlls

    _enable_cuda_dlls()
    try:
        session = ort.InferenceSession(str(MODELS / "embed_tokens.onnx"),
                                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    except Exception as error:  # noqa: BLE001 - report whatever onnxruntime raises
        return False, str(error).splitlines()[0]
    return session.get_providers()[0] == "CUDAExecutionProvider", ", ".join(session.get_providers())


def ensure_models(log):
    missing = [name for name in REQUIRED if not (MODELS / name).exists()]
    if not missing:
        return True
    say(f"Models missing ({', '.join(missing)}): downloading and building them (about 3 GB, once)...")
    for script in ("download.py", "build.py"):
        if run_step(script, [sys.executable, script], log) != 0:
            return False
    return all((MODELS / name).exists() for name in REQUIRED)


# ---------------------------------------------------------------- steps


def clean(line):
    """Drop ONNX Runtime's ScatterND warnings: thousands per run on CUDA, hiding real errors.

    On Windows it writes them as UTF-16, so they arrive with NUL characters in between.
    """
    text = line.replace("\x00", "")
    if "ScatterND" in text or (text != line and not text.strip()):
        return None
    return text


def run_step(name, command, log, output=None):
    """Run a command, echoing and logging its output. Returns the exit code."""
    say(f"\n=== {name}: {' '.join(str(c) for c in command[1:])}")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    t0 = time.perf_counter()
    lines = []
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", env=env) as proc:
        for raw in proc.stdout:
            line = clean(raw)
            if line is None:
                continue
            print(line, end="", flush=True)
            lines.append(line)
    seconds = time.perf_counter() - t0
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n=== {name} (exit {proc.returncode}, {seconds:.0f} s)\n$ {' '.join(str(c) for c in command)}\n")
        f.writelines(lines)
    if output:
        Path(output).write_text("".join(lines), encoding="utf-8")
    say(f"=== {name} finished: exit {proc.returncode}, {seconds / 60:.1f} min")
    return proc.returncode


def steps(out, cuda, quick, audio):
    py = sys.executable
    dev = ["--cuda"] if cuda else []
    bench_size = ["--limit", "3", "--runs", "1", "--decoder-runs", "1"] if quick else []
    stream_size = ["--limit", "3", "--runs", "1"] if quick else []
    spec_size = ["--only", "casual-01", "question-01"] if quick else []
    return [
        ("control", [py, "bench.py", *dev, "--generator", "reference", "--label", "control",
                     "--output", str(out / "control.jsonl"), *bench_size], None),
        ("bound", [py, "bench.py", *dev, "--generator", "bound", "--label", "bound",
                   "--output", str(out / "bound.jsonl"), *bench_size], None),
        ("compare", [py, "compare.py", str(out / "control.jsonl"), str(out / "bound.jsonl"),
                     "--min-generation-gain", "0.25"], out / "compare.txt"),
        ("stream", [py, "stream_bench.py", *dev, "--label", "stream", "--output", str(out / "stream.jsonl"),
                    *(["--save-audio", str(out / "stream-clips")] if audio else []), *stream_size], None),
        ("speculative", [py, "speculative.py", "study", *dev, "--output", str(out / "speculative.json"),
                         *spec_size], None),
    ]


# ---------------------------------------------------------------- summary


def records(path, kind):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("type") == kind:
            rows.append(row)
    return rows


def ms(seconds):
    return "-" if seconds is None else f"{seconds * 1000:.0f} ms"


def mb(value):
    return "-" if value is None else f"{value:.0f} MB"


def summarize(out, results, env, cuda):
    lines = [f"# GPU run {out.name}", "", f"- Device: {env.get('gpu') or ('CPU' if not cuda else 'unknown')}",
             f"- Python {env.get('python')}, onnxruntime {env.get('onnxruntime')}, {env.get('platform')}", ""]
    lines += ["| Step | Exit | Minutes |", "|---|---|---|"]
    lines += [f"| {name} | {code} | {minutes:.1f} |" for name, code, minutes in results]

    control, bound = (records(out / f"{n}.jsonl", "summary") for n in ("control", "bound"))
    if control and bound:
        c, b = control[-1], bound[-1]
        cg, bg = c["generation_s"]["p50"], b["generation_s"]["p50"]
        lines += ["", "## P1: token generation", "",
                  "| | Control (original loop) | Bound loop |", "|---|---|---|",
                  f"| Generation p50 | {cg:.3f} s | {bg:.3f} s |",
                  f"| Tokens/s p50 | {c.get('tokens_per_s_p50')} | {b.get('tokens_per_s_p50')} |",
                  f"| Total p50 | {c['total_s']['p50']:.3f} s | {b['total_s']['p50']:.3f} s |",
                  f"| RTF p50 | {c['rtf']['p50']:.3f} | {b['rtf']['p50']:.3f} |",
                  f"| Passed runs | {c['ok_timed_runs']}/{c['timed_runs']} | {b['ok_timed_runs']}/{b['timed_runs']} |",
                  f"| Peak VRAM | {mb(c.get('peak_vram_mb'))} | {mb(b.get('peak_vram_mb'))} |",
                  "", f"Generation is **{abs(1 - bg / cg) * 100:.0f}% {'faster' if bg < cg else 'slower'}** "
                  "with the bound loop (goal: 25% faster)."]
    compare = out / "compare.txt"
    if compare.exists():
        text = compare.read_text(encoding="utf-8")
        same = re.search(r"identical tokens\s+(\d+/\d+)", text)
        verdict = text.strip().splitlines()[-1] if text.strip() else "?"
        lines.append(f"compare.py: **{verdict}**" + (f", identical tokens {same.group(1)} prompts." if same else "."))

    streams = records(out / "stream.jsonl", "stream_summary")
    if streams:
        lines += ["", "## P2: streaming", "", "| Mode | First audio p50 | p95 | Runs with gaps | RTF p50 | Meets target |",
                  "|---|---|---|---|---|---|"]
        for s in streams:
            fa = s.get("first_audio_s", {})
            lines.append(f"| {s.get('mode')} | {ms(fa.get('p50'))} | {ms(fa.get('p95'))} | "
                         f"{s.get('underrun_runs')}/{s.get('timed_runs')} | {s.get('rtf_p50', 0):.2f} | "
                         f"{'yes' if s.get('meets_target') else 'no'} |")
        lines.append("\nTarget: first audio p50 < 300 ms, p95 < 500 ms, no gaps. Listen to stream-clips/*.window.wav for seams.")

    spec = out / "speculative.json"
    if spec.exists():
        s = json.loads(spec.read_text(encoding="utf-8"))
        best = max(((name, k, v) for name, row in s.get("speedup", {}).items() for k, v in row.items()),
                   key=lambda x: x[2], default=None)
        lines += ["", "## P4: speculative decoding", "",
                  f"- Target step: {s.get('target_step_ms')} ms",
                  f"- Verify cost (k: x one step): {s.get('verify_cost')}",
                  f"- Draft cost by layers: {s.get('draft_cost')}",
                  f"- Acceptance: {s.get('alpha')}"]
        if best:
            lines.append(f"- Best untrained option: {best[0]} with k={best[1]}, {best[2]}x "
                         f"({'faster' if best[2] > 1 else 'slower'} than no speculation)")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def make_zip(out):
    path = out.with_suffix(".zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out.rglob("*")):
            if file.is_file():
                z.write(file, Path(out.name) / file.relative_to(out))
    return path


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="3 prompts and single runs, to check the setup")
    parser.add_argument("--cpu", action="store_true", help="Run without CUDA (for testing this script)")
    parser.add_argument("--no-audio", action="store_true", help="Leave streaming clips out of the zip")
    parser.add_argument("--out", help="Results folder (default results/gpu-run-<time>)")
    args = parser.parse_args()
    cuda = not args.cpu

    say("Sayro GPU benchmark run" + (" (quick)" if args.quick else " - takes about 25 minutes"))
    problems, notes, env = check_setup(cuda)
    for note in notes:
        say(f"Note: {note}")
    if problems:
        say("\nCannot start:\n  - " + "\n  - ".join(problems))
        sys.exit(2)

    out = Path(args.out) if args.out else ROOT / "results" / f"gpu-run-{stamp()}{'-quick' if args.quick else ''}"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "log.txt"
    if not ensure_models(log):
        say("\nCannot start: the models could not be downloaded or built. See " + str(log))
        sys.exit(2)
    if cuda:
        ok, detail = cuda_works()
        env["cuda_session"] = detail
        if not ok:
            say(f"\nCannot start: CUDA did not load ({detail}). Check the driver and the onnxruntime-gpu install.")
            sys.exit(2)
        say(f"CUDA works: {detail}")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    env["packages"] = freeze.stdout.split()
    (out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    results = []
    for name, command, output in steps(out, cuda, args.quick, not args.no_audio):
        t0 = time.perf_counter()
        code = run_step(name, command, log, output)
        results.append((name, code, (time.perf_counter() - t0) / 60))

    summary = summarize(out, results, env, cuda)
    archive = make_zip(out)
    say("\n" + summary)
    failed = [name for name, code, _ in results if code != 0]
    if failed:
        say(f"\nSteps with a non-zero exit: {', '.join(failed)}. compare exits 1 when the speed goal is missed; "
            "the others exit non-zero on errors or failed audio checks. Details are in log.txt.")
    say(f"\nDone. Send this file back: {archive} ({archive.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
