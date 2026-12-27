"""Post-test contrasts on the published card panel. No pick rates enter training."""

import json
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g66_eval import file, read
from v8_collect import digest

PAIRS = (
    ("full", "win"),
    ("full", "off"),
    ("boost", "full"),
    ("full", "aux"),
    ("win", "win65"),
    ("deep", "full"),
    ("full", "bare"),
    ("full", "base"),
    ("off", "bare"),
)


def counts(runs, names, vocab):
    out = np.zeros((len(runs), len(names) + 1, 2), dtype=np.float64)
    ids = {n: i for i, n in enumerate(names)}
    for j, r in enumerate(runs):
        for _, _, options, a, _ in r["picks"]:
            cards = [
                vocab[i][1].removesuffix("_CARD") if k == 17 else None
                for k, i in options
            ]
            for n in set(cards).intersection(ids):
                out[j, ids[n], 1] += 1
                out[j, ids[n], 0] += int(cards[a] == n)
            out[j, -1, 0] += int(options[a][0] == 18)
            out[j, -1, 1] += 1
    return out


def rates(x):
    return np.divide(
        x[..., 0], x[..., 1], where=x[..., 1] > 0, out=np.full_like(x[..., 0], np.nan)
    )


def describe(value, bootstrap):
    t = bootstrap[np.isfinite(bootstrap)]
    if not np.isfinite(value):
        return None
    return {
        "delta": float(value),
        "valid": len(t),
        "interval": np.quantile(t, [0.025, 0.975]).tolist()
        if len(t) > 100 and np.ptp(t) > 1e-12
        else None,
    }


def main():
    src = Path("results/graph15.json")
    panel = json.loads(src.read_text())["community"]
    actors = sorted({a for pair in PAIRS for a in pair})
    vocab = load_vocab()
    games = {a: read(a) for a in actors}
    rng = np.random.default_rng(6428)
    out = {
        "panel": digest(src),
        "source": digest(Path(__file__)),
        "files": {a: digest(file(a)) for a in actors},
    }
    for h in HEROES:
        names = list(panel[h])
        human = rates(np.array(list(panel[h].values()), dtype=float))
        empirical = {a: counts(g[h], names, vocab) for a, g in games.items()}
        # One resample of openings is used for both policies and all cards.
        # Keep the same number from each contiguous 250-opening block.
        idx = (
            rng.integers(250, size=(3000, 4, 250)) + np.arange(4)[None, :, None] * 250
        ).reshape(3000, 1000)
        w = np.array([np.bincount(i, minlength=1000) for i in idx], dtype=float)
        weighted = np.vstack([np.ones((1, 1000)), w])

        def metrics(x, weighted, human):
            r = rates((weighted @ x.reshape(1000, -1)).reshape(len(weighted), -1, 2))
            return np.column_stack([r, np.abs(r[:, :-1] - human).mean(axis=1)])

        values = {a: metrics(x, weighted, human) for a, x in empirical.items()}
        cols = [*names, "skip", "mae"]
        out[h] = {
            "fields": cols,
            "counts": {a: x.sum(0).astype(int).tolist() for a, x in empirical.items()},
            "mae": {
                a: (v[0, -1] if np.isfinite(v[0, -1]) else None)
                for a, v in values.items()
            },
            "pairs": {
                a + "-" + b: {
                    n: describe(x[0], x[1:])
                    for n, x in zip(cols, (values[a] - values[b]).T, strict=True)
                }
                for a, b in PAIRS
            },
        }
    Path("results/graph66-picks.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
