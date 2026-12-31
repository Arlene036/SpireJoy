"""Measure raw transfer and search disagreement on paired counterfactual outcomes."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g65_panel import paired
from g76_train import read_net
from g113_bank import data, pairs, path
from g113_play import ARMS, CELLS, folder, stamp
from v8_collect import digest

RESULT = Path("results/graph113-transfer.json")


def probability(z):
    p = np.exp(z - z.max())
    return p / p.sum()


def strata(y, ij, scores):
    """The worse action can lose twice, once, or never. The last case tests joy alone."""
    i, j = ij
    if not (y[:, i, 0] == 1).all():
        raise ValueError("a losing action cannot dominate")
    clears = y[:, j, 0].sum(0)
    return {
        "clear": clears == 0,
        "mixed": clears == 1,
        "joy": clears == 2,
        "opposed": scores[i] < scores[j],
    }


def measures(z, y, ij, masks=None):
    win = y[:, :, 0].mean(0)
    value = (y[:, :, 0] * (0.7 + 0.3 * y[:, :, 1])).mean(0)
    p = probability(z)
    i, j = ij
    stats = {
        "top_clear": float(win[z.argmax()]),
        "expected_clear": float(p @ win),
        "expected_value": float(p @ value),
        "top_value": float(value[z.argmax()]),
    }
    if len(i):
        delta = z[i] - z[j]
        stats.update(
            accuracy=float(((delta > 0) + 0.5 * (delta == 0)).mean()),
            loss=float(np.logaddexp(0, -delta).mean()),
        )
        for name, where in (masks or {}).items():
            if where.any():
                d = delta[where]
                stats["accuracy_" + name] = float(((d > 0) + 0.5 * (d == 0)).mean())
    return stats


def summarize(group, nets):
    openings = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    error = 0
    for start in range(0, len(group), 32):
        rows = group[start : start + 32]
        b, e, _, mask = batch([r for _, r, _ in rows])
        scores = {k: net(b, e) for k, net in nets.items()}
        for ix, (s, r, y) in enumerate(rows):
            values = {k: x[ix][mask[ix]].double().numpy() for k, x in scores.items()}
            target = r["logits"].astype(float)
            values["search"] = target
            delta = float(np.abs(values["control"] + r["search"] - target).max())
            if not np.isfinite(delta) or delta > 5e-4:
                raise ValueError("unmatched search baseline")
            error = max(error, delta)
            i, j = pairs(y)
            counts["menus"] += 1
            counts["branches"] += int(y.shape[0] * y.shape[1])
            counts["pairs"] += len(i)
            counts["informative"] += int(bool(len(i)))
            masks = strata(y, (i, j), target)
            for name, where in masks.items():
                counts[name] += int(where.sum())
            counts["tied"] += int((target[i] == target[j]).sum())
            counts["raw_switches"] += int(
                values["full"].argmax() != values["local"].argmax()
            )
            for k, v in values.items():
                for key, number in measures(v, y, (i, j), masks).items():
                    openings[key][s].append((k, number))
    out = {}
    for key, clusters in openings.items():

        def by_actor(k, clusters=clusters):
            return np.array(
                [
                    np.mean([x for actor, x in rows if actor == k])
                    for rows in clusters.values()
                ]
            )

        a = {k: by_actor(k) for k in (*CELLS, "search")}
        out[key] = {
            "openings": len(clusters),
            "means": {k: float(z.mean()) for k, z in a.items()},
            "full-local": paired(a["full"] - a["local"]),
            "search-control": paired(a["search"] - a["control"]),
        }
    return {"counts": counts, "metrics": out, "error": error}


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    nets = {k: read_net(folder(ARMS[k])).eval() for k in CELLS}
    result = {
        "source": digest(Path(__file__)),
        "networks": {k: stamp(k)["source"] for k in CELLS},
        "banks": {},
    }
    for part in ("train", "hold"):
        rows = list(data(part))
        result["banks"][part] = digest(path(part))
        result[part] = {
            h: summarize([(s, r, y) for hero, s, r, y in rows if h == hero], nets)
            for h in HEROES
        }
    return result


if __name__ == "__main__":
    RESULT.write_text(encode(report()) + "\n")
