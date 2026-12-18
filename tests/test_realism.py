"""Tests for the listening test and dataset tools. No models needed."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import dataset  # noqa: E402
import listen  # noqa: E402
import sayro_bench as sb  # noqa: E402


def tone(path, seconds=1.0, amplitude=0.3, rate=24000, channels=1):
    t = np.arange(int(seconds * rate)) / rate
    audio = amplitude * np.sin(2 * np.pi * 220 * t)
    if channels > 1:
        audio = np.stack([audio] * channels, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, rate)


def test_realism_prompts_load():
    prompts = sb.load_prompts(ROOT / "benchmarks" / "realism.jsonl")
    assert len(prompts) == 12
    for p in prompts:
        for term in p.get("key_terms", []):
            assert term in p["text"]


# ---------------------------------------------------------------- listening test


@pytest.fixture
def clip_dirs(tmp_path):
    for name in ("real-01", "real-02", "real-03"):
        tone(tmp_path / "a" / f"{name}.wav", amplitude=0.1)
        tone(tmp_path / "b" / f"{name}.wav", amplitude=0.6)
    tone(tmp_path / "a" / "real-01.8k.wav")  # telephone copies from bench.py are skipped
    tone(tmp_path / "a" / "only-a.wav")  # unmatched names are skipped
    return tmp_path / "a", tmp_path / "b"


def test_build_blinds_and_balances(clip_dirs, tmp_path):
    control, candidate = clip_dirs
    out = tmp_path / "test1"
    items, key = listen.build(control, candidate, out, ROOT / "benchmarks" / "realism.jsonl", seed=3)
    assert len(items) == 6  # 3 clips x clean and phone
    assert {k["condition"] for k in key.values()} == {"clean", "phone"}
    assert {k["A"] for k in key.values()} == {"control", "candidate"}
    assert not (out / "key.json").exists() and listen.key_path(out).exists()
    page = (out / "index.html").read_text(encoding="utf-8")
    embedded = page.split("const ITEMS = ", 1)[1].split(";\n", 1)[0]
    for secret in ("control", "candidate", str(control), str(candidate)):
        assert secret not in embedded
    assert "real-0" not in "".join(p.name for p in (out / "audio").iterdir())
    assert "you're just calling people back" in page
    # Loudness is matched, so the louder candidate cannot give itself away.
    a = sf.read(out / items[0]["files"]["A"])[0]
    b = sf.read(out / items[0]["files"]["B"])[0]
    assert np.sqrt(np.mean(a**2)) == pytest.approx(np.sqrt(np.mean(b**2)), rel=0.02)
    phone = next(i for i in items if i["condition"] == "phone")
    assert sf.info(str(out / phone["files"]["A"])).samplerate == 8000


def ratings(key, prefer, test="test1", rater="alex", error_on=None):
    answers = {}
    for item, k in key["items"].items():
        side = "A" if k["A"] == prefer else "B"
        answer = {f"{s}_{c}": 4 if s == side else 2 for s in "AB" for c in listen.CRITERIA}
        answer["preference"] = side if prefer != "tie" else "tie"
        if error_on:
            answer[("A" if k["A"] == error_on else "B") + "_error"] = True
        answers[item] = answer
    return {"test": test, "rater": rater, "answers": answers}


def write(path, data):
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def built(tmp_path):
    names = [f"real-{i:02d}" for i in range(1, 13)]
    for name in names:
        tone(tmp_path / "a" / f"{name}.wav")
        tone(tmp_path / "b" / f"{name}.wav")
    out = tmp_path / "test1"
    listen.build(tmp_path / "a", tmp_path / "b", out, seed=1)
    return out, json.loads(listen.key_path(out).read_text())


def test_score_clear_candidate_win(built, tmp_path):
    out, key = built
    files = [write(tmp_path / f"{r}.json", ratings(key, "candidate", rater=r)) for r in ("alex", "sam")]
    result = listen.score(out, files)
    assert result["verdict"] == "candidate"
    assert result["total_preferences"]["candidate"] == 48
    assert result["sign_test_p"] < 0.001
    assert result["rater_agreement"] == 1.0
    assert result["means"]["clean candidate naturalness"] == 4


def test_score_keeps_control_when_uncertain(built, tmp_path):
    out, key = built
    files = [
        write(tmp_path / "alex.json", ratings(key, "candidate", rater="alex")),
        write(tmp_path / "sam.json", ratings(key, "control", rater="sam")),
    ]
    result = listen.score(out, files)
    assert result["verdict"] == "keep control"
    assert result["rater_agreement"] == 0.0


def test_score_keeps_control_when_candidate_drops_words(built, tmp_path):
    out, key = built
    data = ratings(key, "candidate", error_on="candidate")
    assert listen.score(out, [write(tmp_path / "r.json", data)])["verdict"] == "keep control"


def test_score_rejects_ratings_from_another_test(built, tmp_path):
    out, key = built
    with pytest.raises(ValueError, match="belongs to test"):
        listen.score(out, [write(tmp_path / "r.json", ratings(key, "candidate", test="other"))])


def test_sign_test():
    assert listen.sign_test(0, 0) == 1.0
    assert listen.sign_test(5, 5) == 1.0
    assert listen.sign_test(10, 0) == pytest.approx(2 / 1024)


# ---------------------------------------------------------------- dataset


def manifest(tmp_path, rows):
    path = tmp_path / "manifest.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def row(session, n, **extra):
    return {"session_id": session, "speaker_id": "agent", "audio": f"audio/{session}-{n}.wav",
            "text": "Yeah, so, um, what time works?", "consent_id": "form-1", **extra}


def test_check_accepts_good_manifest(tmp_path):
    rows = [row(s, n) for s in ("s1", "s2", "s3") for n in range(4)]
    for r in rows:
        tone(tmp_path / r["audio"], seconds=2.0)
    _, problems, stats = dataset.check(manifest(tmp_path, rows))
    assert problems == []
    assert stats["utterances"] == 12 and stats["sessions"] == 3
    assert stats["seconds"] == 24.0


def test_check_reports_problems(tmp_path):
    rows = [
        row("s1", 1, consent_id=""),
        row("s1", 2),  # missing file
        row("s1", 3),
        row("s1", 4),
        row("s1", 5),
        row("s1", 6, start_s=0.5, end_s=5.0),
    ]
    tone(tmp_path / rows[2]["audio"], seconds=30)
    tone(tmp_path / rows[3]["audio"], channels=2)
    tone(tmp_path / rows[4]["audio"], rate=8000)
    tone(tmp_path / rows[5]["audio"], seconds=2.0)
    _, problems, _ = dataset.check(manifest(tmp_path, rows))
    text = "\n".join(problems)
    assert "line 1: missing consent_id" in text
    assert "line 2: cannot read" in text
    assert "line 3: 30.00 s is outside" in text
    assert "line 4: 2 channels" in text
    assert "line 5: 8000 Hz" in text
    assert "line 6: bad start/end" in text


def test_split_holds_out_whole_sessions():
    rows = [row(f"s{s}", n) for s in range(10) for n in range(5)]
    train, heldout = dataset.split(rows, holdout=0.2, seed=4)
    assert len(train) + len(heldout) == 50
    train_sessions = {r["session_id"] for r in train}
    held_sessions = {r["session_id"] for r in heldout}
    assert not train_sessions & held_sessions
    assert len(heldout) == 10
    assert dataset.split(rows, holdout=0.2, seed=4) == (train, heldout)


def test_split_needs_two_sessions():
    with pytest.raises(ValueError):
        dataset.split([row("s1", 1)], 0.5)
