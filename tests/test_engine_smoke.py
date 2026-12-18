"""End-to-end check on CPU. Skipped unless download.py and build.py have been run."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
sys.path.insert(0, str(ROOT))

pytest.importorskip("onnxruntime")
sf = pytest.importorskip("soundfile")
pytest.importorskip("tokenizers")
if not (MODELS / "three.onnx").exists():
    pytest.skip("models not downloaded and built", allow_module_level=True)

import sayro_bench as sb  # noqa: E402
from sayro_engine import SAMPLE_RATE, Engine  # noqa: E402

TEXT = "Hi, thanks for calling."


@pytest.fixture(scope="module")
def engine():
    reference, rate = sf.read(MODELS / "default_voice.wav", dtype="float32")
    assert rate == SAMPLE_RATE
    engine = Engine("three", models=MODELS)
    engine.condition(reference)
    return engine


def test_short_prompt_gives_valid_audio(engine):
    s = engine.synthesize(TEXT, seed=41)
    assert 0 < len(s.tokens) < 500
    assert sb.check_audio(s.audio, TEXT)["errors"] == []


def test_same_seed_gives_same_tokens(engine):
    assert engine.generate(TEXT, seed=41) == engine.generate(TEXT, seed=41)


LONG = "Oh, okay. So when you're out on a job, you're just calling people back whenever you get a chance?"


def test_window_stream_covers_every_token(engine):
    from sayro_stream import SAMPLES_PER_TOKEN, StreamConfig

    tokens = []
    chunks = list(engine.stream(LONG, seed=41, config=StreamConfig(), tokens_out=tokens))
    assert len(chunks) > 2
    assert tokens == engine.generate(LONG, seed=41)
    audio = np.concatenate(chunks)
    assert audio.size == len(tokens) * SAMPLES_PER_TOKEN
    assert sb.check_audio(audio, LONG)["errors"] == []


def test_phrase_stream_yields_each_phrase(engine):
    from sayro_stream import StreamConfig, split_phrases

    chunks = list(engine.stream(LONG, seed=41, config=StreamConfig(mode="phrase")))
    assert len(chunks) == len(split_phrases(LONG))
    assert sb.check_audio(np.concatenate(chunks), LONG)["errors"] == []


@pytest.mark.parametrize("mode", ["window", "phrase"])
def test_cancel_stops_stream(engine, mode):
    import threading

    from sayro_stream import StreamConfig

    cancel = threading.Event()
    stream = engine.stream(LONG, seed=41, cancel=cancel, config=StreamConfig(mode=mode))
    next(stream)
    cancel.set()
    assert list(stream) == []


@pytest.mark.parametrize("seed", [41, 66])
def test_bound_generator_matches_reference(engine, seed):
    text = "Your total comes to $1,249.50, including tax."
    engine.generator = "bound"
    bound = engine.generate(text, seed=seed)
    engine.generator = "reference"
    reference = engine.generate(text, seed=seed)
    engine.generator = "bound"
    assert bound == reference
