import numpy as np
from sayro_engine import Engine
from sayro_stream import SAMPLES_PER_TOKEN as S, crossfade


def blend(tail, audio, a, b, fade):
    if tail is None or not len(tail):
        return audio[a:b].copy()
    n = min(fade, len(tail), b - a)
    r = min(150, a, b - a - n)
    if r < 1 or n < 96:
        return crossfade(tail, audio[a:b].copy())
    t = tail[:n].astype(float)
    buf = audio[a - r : a + r + n].astype(float)
    energies = np.cumsum(np.r_[0.0, buf * buf])
    corr = np.correlate(buf, t, "valid") / np.sqrt(
        np.maximum(1.0e-15, (t @ t) * (energies[n:] - energies[:-n]))
    )
    offset = int(np.argmax(corr - 0.045 * np.abs(np.arange(-r, r + 1)) / r)) - r
    rho = float(corr[r + offset])
    if rho < 0.3:
        return crossfade(tail, audio[a:b].copy())
    w = audio[a + offset : b].copy()
    u = (1 - np.cos(np.pi * (np.arange(n) + 0.5) / n)) * 0.5
    w[:n] = ((1 - u) * t + u * w[:n]) / np.sqrt(1 - 2 * (1 - rho) * u * (1 - u))
    return w


class AlignedEngine(Engine):
    def _decode_window(self, tokens, start, stop, tail, fade, cfg):
        lo = max(0, start - cfg.context_tokens)
        audio = self.decode(tokens[lo:], cfg.prompt_tokens)
        a, b = (start - lo) * S, (stop - lo) * S
        return blend(tail, audio, a, b, fade), audio[b : b + fade]
