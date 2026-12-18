import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gpu_run  # noqa: E402


def bench_summary(generation, tokens_per_s, vram=None):
    return {"type": "summary", "generation_s": {"p50": generation}, "total_s": {"p50": generation + 0.4},
            "rtf": {"p50": 0.4}, "tokens_per_s_p50": tokens_per_s, "ok_timed_runs": 90, "timed_runs": 90,
            "peak_vram_mb": vram}


def write_jsonl(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_summary_reports_each_priority(tmp_path):
    write_jsonl(tmp_path / "control.jsonl", {"type": "meta"}, bench_summary(2.0, 50.0, 3100.0))
    write_jsonl(tmp_path / "bound.jsonl", bench_summary(1.2, 83.0, 3150.0))
    (tmp_path / "compare.txt").write_text("identical tokens 30/30 prompts\n\nPASS\n", encoding="utf-8")
    write_jsonl(tmp_path / "stream.jsonl",
                {"type": "stream_summary", "mode": "window", "first_audio_s": {"p50": 0.21, "p95": 0.33},
                 "underrun_runs": 0, "timed_runs": 60, "rtf_p50": 0.4, "meets_target": True})
    (tmp_path / "speculative.json").write_text(json.dumps(
        {"target_step_ms": 9.5, "verify_cost": {"2": 1.1}, "draft_cost": {"4": 0.2}, "alpha": {"L4": 0.05},
         "speedup": {"L4": {"1": 0.8, "2": 0.7}, "ngram": {"1": 0.9}}}), encoding="utf-8")
    results = [("control", 0, 20.0), ("bound", 0, 15.0), ("compare", 0, 0.0)]
    text = gpu_run.summarize(tmp_path, results, {"gpu": "RTX 4070", "python": "3.11"}, cuda=True)

    assert (tmp_path / "SUMMARY.md").read_text(encoding="utf-8") == text + "\n"
    assert "40% faster" in text
    assert "compare.py: **PASS**, identical tokens 30/30 prompts." in text
    assert "| window | 210 ms | 330 ms | 0/60 | 0.40 | yes |" in text
    assert "3100 MB" in text
    assert "ngram with k=1, 0.9x (slower" in text


def test_summary_handles_slower_candidate_and_missing_files(tmp_path):
    write_jsonl(tmp_path / "control.jsonl", bench_summary(2.0, 50.0))
    write_jsonl(tmp_path / "bound.jsonl", bench_summary(2.1, 48.0))
    text = gpu_run.summarize(tmp_path, [("control", 0, 1.0), ("stream", 1, 0.5)], {}, cuda=False)
    assert "5% slower" in text
    assert "| - | - |" in text  # no VRAM on CPU
    assert "P2" not in text and "P4" not in text
    assert "| stream | 1 | 0.5 |" in text


def test_quick_steps_limit_every_benchmark(tmp_path):
    steps = {name: cmd for name, cmd, _ in gpu_run.steps(tmp_path, cuda=True, quick=True, audio=False)}
    assert list(steps) == ["control", "bound", "compare", "stream", "speculative"]
    for name in ("control", "bound", "stream"):
        assert "--limit" in steps[name] and "--cuda" in steps[name]
    assert "--save-audio" not in steps["stream"]
    assert "--min-generation-gain" in steps["compare"]
    full = {name: cmd for name, cmd, _ in gpu_run.steps(tmp_path, cuda=False, quick=False, audio=True)}
    assert all("--cuda" not in cmd and "--limit" not in cmd for cmd in full.values())
    assert "--save-audio" in full["stream"]


def test_clean_drops_only_scatternd_noise():
    wide = "\x00".join("[W:onnxruntime] ScatterND with reduction=='none'\n")
    assert gpu_run.clean(wide) is None
    assert gpu_run.clean("\x00\n") is None
    assert gpu_run.clean("\n") == "\n"
    assert gpu_run.clean("\x00Traceback (most recent call last):\n") == "Traceback (most recent call last):\n"
    assert gpu_run.clean("generation p50 1.2s\n") == "generation p50 1.2s\n"


def test_zip_contains_whole_run_folder(tmp_path):
    out = tmp_path / "gpu-run-x"
    (out / "stream-clips").mkdir(parents=True)
    (out / "SUMMARY.md").write_text("hi", encoding="utf-8")
    (out / "stream-clips" / "a.wav").write_bytes(b"RIFF")
    archive = gpu_run.make_zip(out)
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == ["gpu-run-x/SUMMARY.md", "gpu-run-x/stream-clips/a.wav"]
