from aligned import blend
from sayro_engine import Engine
import numpy as np


class Smooth(Engine):
    def _decode_window(self, tokens, start, stop, tail, fade, cfg):
        lo = max(0, start - cfg.context_tokens)
        x = self.decode(tokens[lo:], cfg.prompt_tokens)
        a = (start - lo) * 960
        b = (stop - lo) * 960
        if tail is not None:
            prev, shift = tail
            a += shift
        shift = 0
        if stop < len(tokens) and b - a > 3400:
            offsets = np.arange(-1440, 961, 120)
            rms = np.array([np.mean(x[b + k : b + k + fade] ** 2) for k in offsets])
            shift = int(
                offsets[np.argmin(rms + 0.06 * np.mean(rms) * abs(offsets) / 1440)]
            )
        b += shift
        chunk = blend(prev if tail is not None else None, x, a, b, fade)
        return chunk, (x[b : b + fade], shift)
