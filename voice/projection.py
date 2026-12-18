"""Predict the fraction of each future interval occupied by each speaker from preceding activity. Offline replay only."""

from turn import *


def build(name):
    def get(j):
        b = np.load(base.parent / "voicefit" / f"{name}-speaker{j}.flac.features.npz")[
            "db"
        ]
        return (b > np.percentile(b, 95) - 24).astype(float)

    a, c = get(1), get(2)
    T = np.arange(500, len(a) - 120, 5)

    def bins(x, bounds):
        z = np.r_[0, np.cumsum(x)]
        return np.column_stack(
            [(z[T + r] - z[T + l]) / (r - l) for l, r in zip(bounds, bounds[1:])]
        )

    X = np.column_stack(
        [bins(x, [-500, -300, -200, -100, -50, -30, -20, -10, -5, 0]) for x in (a, c)]
    )
    Y = np.column_stack([bins(x, [0, 20, 60, 120]) for x in (a, c)])
    return X, Y


train = [
    build(n)
    for n in [
        "more-artist-dessa",
        "more-ohmagad",
        "life-advice",
        "more-wise-dessa",
        "more-poor-elina",
    ]
]
X, Y = map(np.vstack, zip(*train))
rng = np.random.default_rng(42)
a = rng.normal(size=(18, 32)) * 0.23
b = rng.normal(size=(32, 6)) * 0.16


def infer(x):
    return sigmoid(np.tanh(x @ a) @ b)


for i in range(2400):
    ix = rng.integers(0, len(X), 256)
    x = X[ix]
    y = Y[ix]
    h = np.tanh(x @ a)
    p = sigmoid(h @ b)
    g = (p - y) / len(x)
    a -= 0.18 * x.T @ ((g @ b.T) * (1 - h * h))
    b -= 0.18 * h.T @ g
np.savez("projection.npz", a=a, b=b)
print("training windows", len(X))
for name in ["ai-release", "more-refund"]:
    x, y = build(name)
    p = infer(x)
    persistence = x[:, [8, 8, 8, 17, 17, 17]]
    print(name, len(x), "MSE learned vs constant vs continue last 50ms")
    for z in [p, Y.mean(0), persistence]:
        print(np.round(np.mean((z - y) ** 2, axis=0), 4))
