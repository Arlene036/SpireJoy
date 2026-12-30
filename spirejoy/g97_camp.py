"""Separate a uniform rest shift from a context-dependent change on binary menus."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g97_bank import BASE, FIELDS, bank
from g97_nav import OUT, probabilities
from g97_play import PARENT
from v8_collect import digest


def analyze(delta, y):
    """Symmetric decomposition at the observed mean shift, resampling whole menus."""
    delta = np.asarray(delta, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(delta) != len(y) or y.ndim != 1 or delta.ndim != 1 or len(delta) < 2:
        raise ValueError("invalid matched menus")

    def split(d, x):
        total = (d * x).mean(-1)
        uniform = d.mean(-1) * x.mean(-1)
        return np.stack([total, uniform, total - uniform], axis=-1)

    idx = np.random.default_rng(970107).integers(len(y), size=(3000, len(y)))
    bounds = np.quantile(split(delta[idx], y[idx]), [0.025, 0.975], axis=0)
    return dict(
        zip(
            ("total", "mean_shift", "covariance"),
            np.vstack([split(delta, y), bounds]).T.tolist(),
            strict=True,
        )
    )


def compare(rows):
    keys = [list(r["cat"][r["cls_tok"], 17]) for r in rows]
    indices = [j for j, x in enumerate(keys) if sorted(x) == [1574, 1575]]
    valid = [rows[i] for i in indices]
    rest = [keys[i].index(1574) for i in indices]
    p = {}
    for k in ("practice", "terminal", "bridge"):
        model = read_net(PARENT / "step128" if k == "practice" else BASE / ("nav_" + k))
        p[k] = np.array(
            [
                x[i]
                for x, i in zip(
                    probabilities(model, valid, k == "practice"), rest, strict=True
                )
            ]
        )
    gaps = np.stack(
        [
            (x["returns"][:, i] - x["returns"][:, 1 - i]).mean(0)
            for x, i in zip(valid, rest, strict=True)
        ]
    )
    out = {
        "binary": len(valid),
        "total": len(rows),
        "rest": {k: paired(x) for k, x in p.items()},
        "rest_minus_upgrade": {
            t: paired(x) for t, x in zip(FIELDS, gaps.T, strict=True)
        },
    }
    for a, b in (
        ("bridge", "terminal"),
        ("bridge", "practice"),
        ("terminal", "practice"),
    ):
        d = p[a] - p[b]
        out[a + "-" + b] = {
            "rest_delta": paired(d),
            "increases": int((d > 0).sum()),
            "to_rest": int(((p[a] > 0.5) & (p[b] <= 0.5)).sum()),
            "to_upgrade": int(((p[b] > 0.5) & (p[a] <= 0.5)).sum()),
            "metrics": {t: analyze(d, x) for t, x in zip(FIELDS, gaps.T, strict=True)},
        }
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = bank(part="panel")
    result = {
        h: compare([r for r in rows if r["dtype"] == 15 and r["hero"] == h])
        for h in HEROES
    }
    result.update(source=digest(Path(__file__)), nav=digest(OUT))
    Path("results/graph97-camp.json").write_text(encode(result) + "\n")
