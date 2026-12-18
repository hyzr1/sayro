"""Regression tests for the benchmark harness. No models or ONNX Runtime needed."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sayro_bench as sb  # noqa: E402

PROMPTS = ROOT / "benchmarks" / "prompts.jsonl"
TEXT = "Thanks for calling, how can I help?"  # 7 spoken units


def speech(seconds, amplitude=0.3, frequency=220, fade=0.05):
    t = np.arange(int(seconds * sb.SAMPLE_RATE)) / sb.SAMPLE_RATE
    audio = amplitude * np.sin(2 * np.pi * frequency * t)
    n = int(fade * sb.SAMPLE_RATE)
    if n:
        audio[-n:] *= np.linspace(1, 0, n)
    return audio.astype(np.float32)


# ---------------------------------------------------------------- prompts


def test_prompt_set_matches_roadmap():
    prompts = sb.load_prompts(PROMPTS)
    assert len(prompts) == 30
    counts = Counter(p["category"] for p in prompts)
    assert set(counts) == set(sb.CATEGORIES)
    assert min(counts.values()) >= 4


def test_prompts_stay_short():
    for prompt in sb.load_prompts(PROMPTS):
        assert len(prompt["text"]) <= 160, prompt["id"]
        assert sb.spoken_units(prompt["text"]) <= 40, prompt["id"]


def test_key_terms_appear_in_text():
    for prompt in sb.load_prompts(PROMPTS):
        for term in prompt.get("key_terms", []):
            assert term in prompt["text"], (prompt["id"], term)


def test_load_prompts_rejects_duplicates(tmp_path):
    path = tmp_path / "p.jsonl"
    line = json.dumps({"id": "a", "category": "casual", "text": "Hi."})
    path.write_text(line + "\n" + line + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        sb.load_prompts(path)


def test_load_prompts_rejects_unknown_category(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"id": "a", "category": "poem", "text": "Hi."}) + "\n")
    with pytest.raises(ValueError, match="category"):
        sb.load_prompts(path)


# ---------------------------------------------------------------- checks


def test_check_accepts_plausible_speech():
    result = sb.check_audio(speech(2.5), TEXT)
    assert result["errors"] == []
    assert result["warnings"] == []
    assert result["rate"] == pytest.approx(2.8)


def test_check_flags_non_finite():
    audio = speech(2.5)
    audio[100] = np.nan
    assert sb.check_audio(audio, TEXT)["errors"] == ["non_finite"]


def test_check_flags_silence_and_empty():
    assert sb.check_audio(np.zeros(48000, np.float32), TEXT)["errors"] == ["silent"]
    assert sb.check_audio(np.zeros(0, np.float32), TEXT)["errors"] == ["empty"]


def test_check_flags_truncation():
    assert "too_short_for_text" in sb.check_audio(speech(0.5), TEXT)["errors"]


def test_check_flags_runaway_generation():
    assert "too_long_for_text" in sb.check_audio(speech(15), "Yes, okay.")["errors"]


def test_check_flags_wrong_format():
    assert "sample_rate_16000" in sb.check_audio(speech(2.5), TEXT, sample_rate=16000)["errors"]
    assert "not_mono" in sb.check_audio(np.stack([speech(2.5)] * 2, 1), TEXT)["errors"]


def test_check_warns_on_abrupt_end_and_overload():
    assert "abrupt_end" in sb.check_audio(speech(2.5, fade=0), TEXT)["warnings"]
    assert "over_full_scale" in sb.check_audio(speech(2.5, amplitude=1.2), TEXT)["warnings"]


def test_spoken_units_count_digits():
    assert sb.spoken_units("It's $49 a month.") == 5


def test_telephone_band_limits_and_resamples():
    tone = speech(1.0, frequency=1000, fade=0)
    out = sb.telephone(tone)
    assert out.size == tone.size // 3
    rms = lambda x: float(np.sqrt(np.mean(x[200:-200] ** 2)))  # noqa: E731
    assert rms(out) > 0.8 * rms(tone)
    assert rms(sb.telephone(speech(1.0, frequency=6000, fade=0))) < 0.02 * rms(tone)
    assert rms(sb.telephone(speech(1.0, frequency=50, fade=0))) < 0.1 * rms(tone)


def test_tokens_digest_is_stable():
    assert sb.tokens_digest([1, 2, 3]) == sb.tokens_digest(np.array([1, 2, 3]))
    assert sb.tokens_digest([1, 2, 3]) != sb.tokens_digest([1, 2, 4])


# ---------------------------------------------------------------- statistics


def test_percentile():
    assert sb.percentile([1, 2, 3, 4, 5], 50) == 3
    assert sb.percentile([], 50) is None
    assert sb.percentile([None, 2.0], 95) == 2.0


def records(generation=1.0, decoder=0.3, failed=(), sha="aaa", gpu="RTX 4070", seed=41):
    out = [
        {
            "type": "meta",
            "hardware": {"cpu": "cpu", "gpu": gpu},
            "runtime": {"onnxruntime": "1.23.2"},
            "config": {"seed": seed, "prompts_sha256": "p", "reference_id": "r", "cuda": True},
        },
        {"type": "cold", "cold_start_s": 9.0},
    ]
    for pid in ("a", "b", "c"):
        for k in range(4):  # one warmup, three timed
            ok = pid not in failed
            run = {"type": "run", "prompt_id": pid, "index": k, "timed": k > 0, "ok": ok}
            if ok:
                g = generation * (10 if k == 0 else 1)  # slow warmup must be ignored
                run.update(
                    tokens=150, tokens_sha=sha, generation_s=g, decoder_s=decoder,
                    total_s=g + decoder, audio_s=6.0, checks={"errors": [], "warnings": []},
                )
            else:
                run["checks"] = {"errors": ["token_limit"], "warnings": []}
            out.append(run)
        out.append({"type": "decoder_fixed", "prompt_id": pid, "tokens": 150, "times_s": [decoder] * 3})
    return out


def test_summarize_uses_only_warm_successful_runs():
    s = sb.summarize(records(failed=("c",)))
    assert s["timed_runs"] == 9
    assert s["ok_timed_runs"] == 6
    assert s["failed_prompts"] == ["c"]
    assert s["generation_s"]["p50"] == 1.0
    assert s["total_s"]["p95"] == pytest.approx(1.3)
    assert s["tokens_per_s_p50"] == 150
    assert s["rtf"]["p50"] == pytest.approx(1.3 / 6, abs=1e-4)  # summaries round to 4 places
    assert s["cold_start_s"] == 9.0
    assert s["decoder_fixed_ms_per_token_p50"] == pytest.approx(2.0)
    assert s["nondeterministic_prompts"] == []


def test_summarize_flags_nondeterministic_tokens():
    data = records()
    next(r for r in data if r.get("type") == "run" and r["timed"])["tokens_sha"] = "bbb"
    assert sb.summarize(data)["nondeterministic_prompts"] == ["a"]


# ---------------------------------------------------------------- comparison


def test_compare_identical_runs_pass():
    result = sb.compare(records(), records())
    assert result["problems"] == []
    assert result["mismatches"] == []
    assert result["identical_token_prompts"] == 3


def test_compare_flags_slowdown():
    result = sb.compare(records(), records(generation=1.2))
    assert any(p.startswith("generation_s p50") for p in result["problems"])
    assert any(p.startswith("total_s p95") for p in result["problems"])


def test_compare_accepts_small_noise():
    assert sb.compare(records(), records(generation=1.03))["problems"] == []


def test_compare_flags_new_failures():
    result = sb.compare(records(), records(failed=("b",)))
    assert "new failures: b" in result["problems"]


def test_compare_reports_setup_mismatch():
    result = sb.compare(records(), records(gpu="RTX 3060", seed=7))
    assert len(result["mismatches"]) == 2


def test_compare_generation_gain_target():
    assert sb.compare(records(), records(generation=0.7), min_generation_gain=0.25)["problems"] == []
    result = sb.compare(records(), records(generation=0.9), min_generation_gain=0.25)
    assert any("below the 25% target" in p for p in result["problems"])


def test_compare_counts_changed_tokens():
    assert sb.compare(records(), records(sha="zzz"))["identical_token_prompts"] == 0
