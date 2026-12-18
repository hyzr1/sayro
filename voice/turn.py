import numpy as np
from pathlib import Path

base = Path(__file__).parent


def feats(b):
    b = np.asarray(b[-500:], float)
    a = b > -24
    tail = b[a][-15:]
    return [
        1,
        *[a[-w:].sum() / w for w in [10, 25, 50, 100, 200, 500]],
        *[np.sum(np.diff(a[-w:].astype(int)) == 1) / 5 for w in [100, 300, 500]],
        *(
            list(
                np.clip(
                    [
                        tail.mean() / 20,
                        tail.std() / 12,
                        (tail[-4:].mean() - tail[:4].mean()) / 15,
                    ],
                    -2,
                    2,
                )
            )
            if len(tail)
            else [0] * 3
        ),
    ]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def examples(name):
    d = base.parent / "voicefit"

    def track(j):
        x = np.load(d / f"{name}-speaker{j}.flac.features.npz")["db"]
        return x - np.percentile(x, 95)

    b = track(1)
    a = b > -24
    r = track(2) > -24
    rows = []
    for i in range(50, len(b) - 150, 5):
        if not (a[i - 5 : i].any() and a[i - 35 : i].sum() > 8):
            continue
        if a[i : i + 18].any():
            continue
        resume = np.where(a[i + 18 : i + 150])[0]
        delay = (resume[0] + 18) * 10 if len(resume) else 1500
        # Short partner vocalization during caller's continuation is a weak acknowledgment label
        ack = (
            delay < 650
            and r[i : i + 42].sum() >= 7
            and r[i : i + 100].sum() <= 55
            and a[i + 50 : i + 120].sum() >= 20
            and r[i - 25 : i].sum() < 6
        )
        rows.append((feats(b[max(0, i - 500) : i]), [delay < 650, ack], delay))
    return rows


def prob(x):
    return sigmoid(np.asarray(x) @ weights)


def decide(x):
    if weights is None:
        return 340, 0.0
    hold, ack = prob(x)
    return int(np.clip(340 + 380 * (hold - 0.35), 260, 560)), float(ack)


if __name__ == "__main__":
    rows = sum(
        (
            examples(n)
            for n in [
                "more-artist-dessa",
                "more-ohmagad",
                "life-advice",
                "more-wise-dessa",
                "more-poor-elina",
            ]
        ),
        [],
    )
    X, Y, D = map(np.array, zip(*rows))
    print(len(X), Y.sum(0))
    weights = np.zeros((X.shape[1], 2))
    for i in range(2500):
        weights -= 0.5 * (X.T @ (sigmoid(X @ weights) - Y) / len(X) + 0.001 * weights)
    np.save(base / "turn.npy", weights)
    for n in ["ai-release", "more-refund"]:
        x, y, d = map(np.array, zip(*examples(n)))
        p = prob(x)
        t = np.array([decide(z)[0] for z in x])
        print(n, len(d), y.sum(0), np.percentile(p, [10, 50, 90], axis=0))
        for ms in [np.full(len(d), 340), t]:
            print(
                "cut",
                int(((d > ms) & (d < 650)).sum()),
                "ends",
                int((d >= 650).sum()),
                "median",
                np.median(ms[d >= 650]),
            )
else:
    weights = np.load(base / "turn.npy") if (base / "turn.npy").exists() else None
