"""Tests for the streaming helpers. No models needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sayro_stream import StreamConfig, crossfade, playback, split_phrases, to_pcm16  # noqa: E402


def test_split_phrases_at_punctuation():
    assert split_phrases("Hey! Thanks for calling back. How's your week going so far?") == [
        "Hey! Thanks for calling back.",
        "How's your week going so far?",
    ]


def test_split_phrases_merges_short_tail_and_keeps_numbers():
    assert split_phrases("Your total comes to $1,249.50, including tax.") == [
        "Your total comes to $1,249.50, including tax."
    ]
    assert split_phrases("Okay.") == ["Okay."]
    assert split_phrases("  ") == []


def test_split_phrases_keeps_every_word():
    text = "Oh, okay. So when you're out on a job, you're just calling people back whenever you get a chance?"
    assert " ".join(split_phrases(text)).split() == text.split()


def test_crossfade_is_smooth_and_preserves_length():
    tail = np.ones(480, np.float32)
    chunk = np.zeros(2000, np.float32)
    out = crossfade(tail, chunk)
    assert out.shape == chunk.shape
    assert out[0] > 0.99 and abs(out[479]) < 0.01
    assert np.all(np.diff(out[:480]) <= 0)
    assert np.array_equal(crossfade(None, chunk), chunk)


def test_crossfade_keeps_level_for_matching_signals():
    t = np.arange(2000) / 24000
    tone = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    out = crossfade(tone[:480], tone)
    assert np.max(np.abs(out)) <= 0.5 * np.sqrt(2) + 1e-6


def test_to_pcm16_clips_and_packs():
    data = to_pcm16(np.array([0.0, 0.5, -2.0, 2.0], np.float32))
    assert np.frombuffer(data, "<i2").tolist() == [0, 16383, -32767, 32767]


def test_playback_without_gaps():
    result = playback([0.2, 0.5, 1.0], [0.5, 0.5, 0.5])
    assert result["first_audio_s"] == 0.2
    assert result["underruns"] == 0
    assert result["end_s"] == pytest.approx(1.7)


def test_playback_counts_underruns():
    result = playback([0.2, 1.0, 1.2], [0.3, 0.3, 0.3])
    assert result["underruns"] == 1
    assert result["stall_s"] == pytest.approx(0.5)
    assert result["end_s"] == pytest.approx(1.6)


def test_playback_prebuffer_hides_jitter():
    assert playback([0.2, 1.0], [0.3, 1.0], prebuffer_s=0.5)["underruns"] == 0


def test_stream_config_validation():
    StreamConfig()
    with pytest.raises(ValueError):
        StreamConfig(mode="other")
    with pytest.raises(ValueError):
        StreamConfig(holdback_tokens=0, fade_ms=20)
    with pytest.raises(ValueError):
        StreamConfig(prompt_tokens=0)
    StreamConfig(mode="phrase", holdback_tokens=0)
