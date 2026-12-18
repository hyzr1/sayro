"""Streaming helpers that need only numpy: settings, phrase splitting, crossfades,
PCM16 conversion and a playback simulator for measuring underruns."""

import re
from dataclasses import asdict, dataclass

import numpy as np

SAMPLE_RATE = 24000
SAMPLES_PER_TOKEN = 960  # 25 speech tokens per second


@dataclass
class StreamConfig:
    """How Engine.stream turns tokens into chunks.

    window: decode overlapping token windows while tokens are still being generated.
      first_tokens    audio tokens in the first chunk (25 tokens = 1 s)
      chunk_tokens    audio tokens in each later chunk
      holdback_tokens tokens generated past a chunk's end before it is decoded, so
                      the decoder sees some future context at the boundary
      context_tokens  earlier tokens re-decoded as left context for each window
      fade_ms         crossfade between consecutive windows
    phrase: split text at punctuation and synthesize each phrase whole.
    prompt_tokens: reference prompt tokens given to the decoder. Decoder cost grows
      with this, so streaming defaults to the last 50 (2 s). None uses all of it.
    """

    mode: str = "window"
    first_tokens: int = 8
    chunk_tokens: int = 24
    holdback_tokens: int = 4
    context_tokens: int = 16
    fade_ms: float = 20.0
    prompt_tokens: int = 50

    def __post_init__(self):
        if self.mode not in ("window", "phrase"):
            raise ValueError(f"Unknown stream mode {self.mode!r}")
        if self.first_tokens < 1 or self.chunk_tokens < 1:
            raise ValueError("Chunks need at least one token")
        if self.holdback_tokens < 0 or self.context_tokens < 0 or self.fade_ms < 0:
            raise ValueError("Holdback, context and fade cannot be negative")
        if (
            self.fade_ms / 1000 * SAMPLE_RATE > self.holdback_tokens * SAMPLES_PER_TOKEN
            and self.mode == "window"
        ):
            raise ValueError("Crossfade must fit inside the holdback")
        if self.prompt_tokens is not None and self.prompt_tokens < 1:
            raise ValueError("prompt_tokens must be at least 1 or None")

    def as_dict(self):
        return asdict(self)


def split_phrases(text, min_words=3):
    """Split at sentence and clause punctuation, merging fragments under min_words."""
    pieces = [
        p.strip() for p in re.split(r"(?<=[.!?;:,])\s+", text.strip()) if p.strip()
    ]
    phrases = []
    for piece in pieces:
        if phrases and len(phrases[-1].split()) < min_words:
            phrases[-1] = f"{phrases[-1]} {piece}"
        else:
            phrases.append(piece)
    if len(phrases) > 1 and len(phrases[-1].split()) < min_words:
        last = phrases.pop()
        phrases[-1] = f"{phrases[-1]} {last}"
    return phrases


def crossfade(tail, chunk):
    """Blend the start of chunk with tail (the previous window's overlap), equal power."""
    if tail is None or not len(tail) or not len(chunk):
        return chunk
    n = min(len(tail), len(chunk))
    t = (np.arange(n) + 0.5) / n
    chunk = np.array(chunk, dtype=np.float32)
    chunk[:n] = tail[:n] * np.cos(t * np.pi / 2) + chunk[:n] * np.sin(t * np.pi / 2)
    return chunk


def to_pcm16(chunk, gain=1.0):
    """Float audio to little-endian PCM16 bytes, clipped to full scale."""
    return (
        (np.clip(np.asarray(chunk) * gain, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    )


def playback(ready_s, durations_s, prebuffer_s=0.0):
    """Simulate real-time playback of chunks that become ready at ready_s.

    Playback starts prebuffer_s after the first chunk is ready. A chunk that is
    not ready when the previous one finishes is an underrun (audible gap).
    """
    if not ready_s:
        return {
            "first_audio_s": None,
            "underruns": 0,
            "stall_s": 0.0,
            "max_stall_s": 0.0,
            "end_s": None,
        }
    start = ready_s[0] + prebuffer_s
    end = start + durations_s[0]
    underruns, stall, worst = 0, 0.0, 0.0
    for ready, duration in zip(ready_s[1:], durations_s[1:]):
        gap = ready - end
        if gap > 1e-9:
            underruns += 1
            stall += gap
            worst = max(worst, gap)
            end = ready
        end += duration
    return {
        "first_audio_s": start,
        "underruns": underruns,
        "stall_s": stall,
        "max_stall_s": worst,
        "end_s": end,
    }
