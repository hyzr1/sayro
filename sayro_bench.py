"""Helpers for the Sayro benchmark: prompts, output checks, statistics, comparison.

Needs only numpy, so the regression tests run without models or ONNX Runtime.
"""

import hashlib
import json
import re

import numpy as np

SAMPLE_RATE = 24000
TELEPHONE_RATE = 8000
CATEGORIES = ("casual", "question", "objection", "price", "name", "date")
TIMING_KEYS = ("generation_s", "decoder_s", "total_s")

# Plausible speaking rate, in spoken units per second (words, plus one per digit).
# Faster suggests truncation or dropped words; slower suggests a stall or babble.
MIN_RATE = 1.0
MAX_RATE = 6.0

# Settings that must match for a control/candidate comparison to be fair.
COMPARABLE = (
    ("hardware", "cpu"),
    ("hardware", "gpu"),
    ("runtime", "onnxruntime"),
    ("config", "prompts_sha256"),
    ("config", "reference_id"),
    ("config", "reference_sha256"),
    ("config", "seed"),
    ("config", "exaggeration"),
    ("config", "temperature"),
    ("config", "cuda"),
    ("config", "threads"),
)


# ---------------------------------------------------------------- files


def read_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: {error}") from None
    return records


def load_prompts(path):
    prompts = read_jsonl(path)
    seen = set()
    for prompt in prompts:
        missing = {"id", "category", "text"} - prompt.keys()
        if missing:
            raise ValueError(f"Prompt {prompt.get('id', '?')} lacks {sorted(missing)}")
        if prompt["id"] in seen:
            raise ValueError(f"Duplicate prompt id {prompt['id']}")
        if prompt["category"] not in CATEGORIES:
            raise ValueError(f"Prompt {prompt['id']} has unknown category")
        if not prompt["text"].strip():
            raise ValueError(f"Prompt {prompt['id']} is empty")
        seen.add(prompt["id"])
    if not prompts:
        raise ValueError(f"No prompts in {path}")
    return prompts


def sha256_file(path, length=12):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def tokens_digest(tokens):
    return hashlib.sha256(np.asarray(tokens, np.int64).tobytes()).hexdigest()[:12]


# ---------------------------------------------------------------- audio


def spoken_units(text):
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    return len(words) + len(re.findall(r"\d", text))


def check_audio(audio, text, sample_rate=SAMPLE_RATE, min_rate=MIN_RATE, max_rate=MAX_RATE):
    """Return {"errors": [...], "warnings": [...], ...measurements}.

    Errors fail the run. Warnings are worth a listen but do not fail it.
    """
    audio = np.asarray(audio)
    errors, warnings = [], []
    result = {"errors": errors, "warnings": warnings}
    if sample_rate != SAMPLE_RATE:
        errors.append(f"sample_rate_{sample_rate}")
    if audio.ndim != 1:
        errors.append("not_mono")
    if audio.size == 0:
        errors.append("empty")
        return result
    if not np.isfinite(audio).all():
        errors.append("non_finite")
        return result
    audio = audio.astype(np.float64).ravel()
    peak = float(np.abs(audio).max())
    duration = audio.size / sample_rate
    units = spoken_units(text)
    rate = units / duration
    result.update(
        peak=round(peak, 4),
        audio_s=round(duration, 3),
        spoken_units=units,
        rate=round(rate, 2),
    )
    if peak < 1e-4:
        errors.append("silent")
        return result
    if units and rate > max_rate:
        errors.append("too_short_for_text")
    if units and rate < min_rate:
        errors.append("too_long_for_text")
    if peak > 1.0:
        warnings.append("over_full_scale")
    tail = audio[-int(0.03 * sample_rate) :]
    rms = np.sqrt(np.mean(audio**2))
    if np.sqrt(np.mean(tail**2)) > 0.5 * rms:
        warnings.append("abrupt_end")
    return result


def telephone(audio, sample_rate=SAMPLE_RATE):
    """Band-limit to 300-3400 Hz and resample 24 kHz to 8 kHz, like a phone call."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError("Expected 24 kHz audio")
    n = np.arange(-128, 129)
    window = np.hamming(n.size)

    def lowpass(cutoff):
        w = 2 * cutoff / sample_rate
        return w * np.sinc(w * n) * window

    taps = lowpass(3400) - lowpass(300)
    filtered = np.convolve(np.asarray(audio, np.float64), taps, mode="same")
    return filtered[:: sample_rate // TELEPHONE_RATE].astype(np.float32)


# ---------------------------------------------------------------- statistics


def percentile(values, q):
    values = [v for v in values if v is not None]
    return float(np.percentile(values, q)) if values else None


def _r(value, digits=4):
    return None if value is None else round(value, digits)


def _spread(values):
    return {
        "p50": _r(percentile(values, 50)),
        "p95": _r(percentile(values, 95)),
        "mean": _r(float(np.mean(values)) if values else None),
    }


def first(records, kind):
    return next((r for r in records if r.get("type") == kind), None)


def per_prompt(records):
    """Median timings and token digests of successful timed runs, per prompt."""
    groups = {}
    for r in records:
        if r.get("type") == "run" and r["timed"] and r["ok"]:
            groups.setdefault(r["prompt_id"], []).append(r)
    return {
        pid: {
            "total_s": percentile([r["total_s"] for r in runs], 50),
            "generation_s": percentile([r["generation_s"] for r in runs], 50),
            "tokens": percentile([r["tokens"] for r in runs], 50),
            "tokens_sha": sorted({r["tokens_sha"] for r in runs}),
        }
        for pid, runs in groups.items()
    }


def summarize(records):
    runs = [r for r in records if r.get("type") == "run"]
    timed = [r for r in runs if r["timed"]]
    ok = [r for r in timed if r["ok"]]
    failed = [r for r in runs if not r["ok"]]
    prompts = per_prompt(records)
    summary = {
        "type": "summary",
        "runs": len(runs),
        "timed_runs": len(timed),
        "ok_timed_runs": len(ok),
        "failed_runs": len(failed),
        "failed_prompts": sorted({r["prompt_id"] for r in failed}),
        "warning_runs": sum(bool(r["checks"].get("warnings")) for r in runs),
        "nondeterministic_prompts": sorted(
            pid for pid, p in prompts.items() if len(p["tokens_sha"]) > 1
        ),
    }
    for key in TIMING_KEYS:
        summary[key] = _spread([r[key] for r in ok])
    summary["tokens_per_s_p50"] = _r(
        percentile([r["tokens"] / r["generation_s"] for r in ok if r["generation_s"]], 50), 2
    )
    summary["rtf"] = _spread([r["total_s"] / r["audio_s"] for r in ok if r["audio_s"]])
    summary["audio_s_total"] = _r(sum(r["audio_s"] for r in ok), 2)
    cold = first(records, "cold")
    summary["cold_start_s"] = cold and cold["cold_start_s"]
    fixed = [r for r in records if r.get("type") == "decoder_fixed"]
    summary["decoder_fixed_s"] = _spread([t for r in fixed for t in r["times_s"]]) if fixed else None
    summary["decoder_fixed_ms_per_token_p50"] = (
        _r(percentile([1000 * t / r["tokens"] for r in fixed for t in r["times_s"]], 50), 3)
        if fixed
        else None
    )
    vram = first(records, "vram")
    summary["peak_vram_mb"] = vram and vram["peak_mb"]
    summary["added_vram_mb"] = vram and vram["added_mb"]
    return summary


# ---------------------------------------------------------------- comparison


def _get(record, path):
    for key in path:
        record = (record or {}).get(key)
    return record


def _change(control, candidate):
    if control in (None, 0) or candidate is None:
        return None
    return (candidate - control) / control


def compare(control, candidate, p50_tolerance=0.05, p95_tolerance=0.10, min_generation_gain=None):
    """Compare two benchmark record lists. Lower is better for every timing.

    Returns rows for a table, gating problems, setup mismatches and token agreement.
    """
    cmeta, kmeta = first(control, "meta"), first(candidate, "meta")
    mismatches = []
    for path in COMPARABLE:
        a, b = _get(cmeta, path), _get(kmeta, path)
        if a != b:
            mismatches.append(f"{'.'.join(path)}: {a!r} vs {b!r}")

    cs, ks = summarize(control), summarize(candidate)
    rows, problems = [], []
    for key in TIMING_KEYS:
        for stat, tolerance in (("p50", p50_tolerance), ("p95", p95_tolerance)):
            a, b = cs[key][stat], ks[key][stat]
            change = _change(a, b)
            rows.append((f"{key} {stat}", a, b, change))
            if change is not None and change > tolerance:
                problems.append(
                    f"{key} {stat} regressed {change:+.1%} (limit {tolerance:+.0%})"
                )
    for label, a, b in (
        ("rtf p50", cs["rtf"]["p50"], ks["rtf"]["p50"]),
        ("tokens/s p50", cs["tokens_per_s_p50"], ks["tokens_per_s_p50"]),
        ("cold start s", cs["cold_start_s"], ks["cold_start_s"]),
        ("fixed decoder ms/token", cs["decoder_fixed_ms_per_token_p50"], ks["decoder_fixed_ms_per_token_p50"]),
        ("peak VRAM MB", cs["peak_vram_mb"], ks["peak_vram_mb"]),
    ):
        rows.append((label, a, b, _change(a, b)))

    if ks["ok_timed_runs"] == 0:
        problems.append("candidate has no successful timed runs")
    new_failures = sorted(set(ks["failed_prompts"]) - set(cs["failed_prompts"]))
    if new_failures:
        problems.append(f"new failures: {', '.join(new_failures)}")
    if min_generation_gain is not None:
        a, b = cs["generation_s"]["p50"], ks["generation_s"]["p50"]
        gain = -_change(a, b) if _change(a, b) is not None else None
        if gain is None or gain < min_generation_gain:
            shown = "n/a" if gain is None else f"{gain:.1%}"
            problems.append(
                f"generation p50 gain {shown} is below the {min_generation_gain:.0%} target"
            )

    cp, kp = per_prompt(control), per_prompt(candidate)
    shared = sorted(set(cp) & set(kp))
    identical = [pid for pid in shared if cp[pid]["tokens_sha"] == kp[pid]["tokens_sha"]]
    return {
        "rows": rows,
        "problems": problems,
        "mismatches": mismatches,
        "compared_prompts": len(shared),
        "identical_token_prompts": len(identical),
        "control": cs,
        "candidate": ks,
    }
