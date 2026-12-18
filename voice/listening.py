import numpy as np
from turn import feats, decide


class Listener:
    def __init__(self):
        self.floor = []
        self.reset()

    def reset(self):
        self.buf = b""
        self.db = []
        self.limit = 340
        self.ack = 0
        self.last = 0

    def feed(self, msg):
        data = self.buf + msg
        n = len(data) // 320 * 320
        self.buf = data[n:]
        if not n:
            return
        x = np.frombuffer(data[:n], "<i2").astype(float).reshape(-1, 160) / 32768
        self.db.extend(10 * np.log10(np.mean(x * x, 1) + 1e-10))
        if len(self.db) > 3000:
            self.db = self.db[-3000:]
        b = np.asarray(self.db[-500:])
        b -= max(np.percentile(b, 95), -30)
        nz = np.where(b > -24)[0]
        if len(nz):
            i = nz[-1] + 1
            self.limit, self.ack = decide(feats(b[:i]))

    def style(self, txt):
        level = float(np.percentile(self.db, 90)) if self.db else -20
        if not self.db:
            return "neutral"
        delta = level - np.median(self.floor[-8:]) if self.floor else 0
        self.floor.append(level)
        rate = len(txt.split()) / max(0.5, len(self.db) / 100 - 0.5)
        if delta < -5 or rate < 1.9:
            return "gentle"
        if rate > 3.7 or delta > 5:
            return "brisk"
        return "neutral"


def delivery(answer, style, slow):
    q = answer.rstrip().endswith("?")
    seed, ex, temp = (66, 0.4, 0.75) if q else (93, 0.43, 0.79)
    if style == "gentle":
        ex -= 0.045
        temp -= 0.035
    if style == "brisk":
        ex += 0.025
        temp -= 0.02
    if slow:
        ex = 0.35
        temp = 0.7
    return seed, ex, temp
