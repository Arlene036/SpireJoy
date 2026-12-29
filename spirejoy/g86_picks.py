"""Post-test contrasts on the published card panel. No pick rates enter training."""

import json
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g65_panel import paired
from g66_picks import counts, describe, rates
from g70_effect import summarize
from g86_eval import file, read
from v8_collect import digest

PAIRS = [
    ("full", "binary"),
    ("full", "rank"),
    ("wide", "rank"),
    ("fight", "wide"),
    ("full", "fight"),
    ("full", "wide"),
    ("full", "off"),
    ("boost", "full"),
    ("cold", "full"),
    ("full", "base"),
    ("base", "binary"),
    ("binary", "win"),
]


def common_size(left, right):
    """Compare the same ordinal offer among joint survivors, not end sizes among deaths."""
    same = {n: [] for n in (5, 8)}
    for a, b in zip(left, right, strict=True):
        if (a["hero"], a["opening"]) != (b["hero"], b["opening"]):
            raise ValueError("different openings")
        for n, rows in same.items():
            if all(len(r["picks"]) >= n and r["picks"][n - 1][0] == 1 for r in (a, b)):
                rows.append([len(r["context57"][n - 1][1]) for r in (a, b)])
    result = {}
    for n, rows in same.items():
        if not rows:
            result[str(n)] = {"n": 0}
            continue
        a, b = np.asarray(rows).T
        result[str(n)] = {
            "n": len(rows),
            "a": float(a.mean()),
            "b": float(b.mean()),
            "diff": paired(a - b),
        }
    return result


def main():
    src = Path("results/graph15.json")
    panel = json.loads(src.read_text())["community"]
    actors = sorted({a for pair in PAIRS for a in pair})
    vocab = load_vocab()
    games = {a: read(a) for a in actors}
    effects = {
        "source": digest(Path(__file__)),
        "actor_records": digest(file("full")),
        "names": digest(src),
        "heroes": {
            h: summarize(rs, vocab, panel[h]) for h, rs in games["full"].items()
        },
    }
    Path("results/graph86-effect.json").write_text(encode(effects) + "\n")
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
            "paired_sizes": {
                a + "-" + b: common_size(games[a][h], games[b][h]) for a, b in PAIRS
            },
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
    Path("results/graph86-picks.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
