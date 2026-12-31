"""Evaluate clear and all-win Joy pairs, grouped by hand then by opening."""

from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g113_bank as bank
import g113_repeat_pairs as repeat
from g26_eval import HEROES, encode
from g26_model import batch
from g65_panel import paired
from g76_train import read_net
from g113_play import folder as teacher
from g113_scale import GRID, profile
from g113_transfer import measures
from g114_bank import BASE, data
from g114_play import ARMS, CELLS, folder, stamp
from g114_train import tasks
from v8_collect import digest

RESULT = Path("results/graph114-transfer.json")
ACTORS = (*CELLS, "search")


def held():
    first = list(bank.data("hold"))
    with patch.multiple(bank, BASE=repeat.ROOT, execute=repeat.rerun, key=repeat.key):
        second = list(bank.data("hold"))
    for (h, s, m, y), (a, b, n, v) in zip(first, second, strict=True):
        if (
            (h, s) != (a, b)
            or m.keys() != n.keys()
            or any(not np.array_equal(m[k], n[k]) for k in m)
        ):
            raise ValueError("changed diagnostic hands")
        yield h, s, m, np.concatenate([y, v])


def labels(y, target):
    task = tasks(y)
    groups = {k: len(a) for k, (a, _) in task.items()}
    i, j = (np.concatenate([a[k] for a in task.values()]) for k in range(2))
    masks = {
        "clear": np.arange(len(i)) < groups["clear"],
        "opposed": target[i] < target[j],
    }
    masks["joy"] = ~masks["clear"]
    return (i, j), masks


def top_evidence(local, full, pair, masks):
    """Could an observed comparison actually replace the reference top action?"""
    i, j = pair
    a, b = int(np.argmax(local)), int(np.argmax(full))
    second = int(np.argsort(-np.asarray(local), kind="stable")[1])
    out = Counter(
        against_top=int((j == a).any()),
        involves_top=int(((i == a) | (j == a)).any()),
        top_two=int((((i == a) & (j == second)) | ((i == second) & (j == a))).any()),
        top_two_wrong=int(((j == a) & (i == second)).any()),
    )
    if a != b:
        better = (j == a) & (i == b)
        worse = (i == a) & (j == b)
        if int(better.sum() + worse.sum()) > 1:
            raise ValueError("duplicate or contradictory pair")
        out["unresolved_switches"] += int(not (better | worse).any())
        for name in ("clear", "joy"):
            out[name + "_better"] += int((better & masks[name]).any())
            out[name + "_worse"] += int((worse & masks[name]).any())
    return out


def summarize(rows, nets, scale):
    agg = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    counts = Counter()
    err = 0
    for start in range(0, len(rows), 32):
        group = rows[start : start + 32]
        b, e, _, mask = batch([r for _, r, _ in group])
        logits = {k: net(b, e) for k, net in nets.items()}
        for ix, (s, r, y) in enumerate(group):
            v = {k: z[ix][mask[ix]].double().numpy() for k, z in logits.items()}
            tgt = r["logits"].astype(float)
            v["search"] = tgt
            delta = np.abs(v.pop("teacher") + r["search"] - tgt).max()
            if not np.isfinite(delta) or delta > 5e-4:
                raise ValueError("teacher mismatch")
            err = max(err, float(delta))
            (i, j), masks = labels(y, tgt)
            counts.update(
                menus=1,
                branches=y.shape[0] * y.shape[1],
                pairs=len(i),
                informative=int(bool(len(i))),
                raw_switches=int(v["full"].argmax() != v["local"].argmax()),
            )
            counts.update(top_evidence(v["local"], v["full"], (i, j), masks))
            for name, m in masks.items():
                counts[name] += int(m.sum())
                counts[name + "_hands"] += int(m.any())
            for k, z in v.items():
                stats = measures(z, y, (i, j), masks)
                if len(i):
                    d = z[i] - z[j]
                    stats.update(grid=profile(d), abs_margin=float(np.abs(d).mean()))
                for name, a in stats.items():
                    agg[name][k][s].append(a)
    out = {}
    for name, actors in agg.items():
        openings = list(actors["local"])
        if any(list(actors[k]) != openings for k in ACTORS):
            raise ValueError("opening mismatch")
        scores = {
            k: np.stack([np.mean(a, axis=0) for a in actors[k].values()])
            for k in ACTORS
        }
        if name == "grid":
            if not scale:
                scale.update({k: int(x.mean(0).argmin()) for k, x in scores.items()})
            scores = {k: x[:, scale[k]] for k, x in scores.items()}
            name = "scaled"
        out[name] = {
            "openings": len(openings),
            "means": {k: float(x.mean()) for k, x in scores.items()},
            **{
                "full-" + k: paired(scores["full"] - scores[k])
                for k in ("local", "control")
            },
        }
    return {
        "counts": counts,
        "metrics": out,
        "error": err,
        "temperature": {k: float(GRID[i]) for k, i in scale.items()},
    }


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    nets = {k: read_net(folder(ARMS[k])).eval() for k in CELLS}
    source = teacher(ARMS["control"])
    nets["teacher"] = read_net(source).eval()
    banks = [
        bank.path("train"),
        BASE / "train.json",
        bank.path("hold"),
        repeat.ROOT / "hold.json",
    ]
    result = {
        "source": digest(Path(__file__)),
        "networks": {k: stamp(k)["source"] for k in CELLS},
        "teacher": digest(source / "scratch.pt"),
        "banks": {str(p): digest(p) for p in banks},
    }
    temps = {h: {} for h in HEROES}
    train = set()
    for key, samples in (("train", data()), ("hold", held())):
        rows = list(samples)
        if key == "train":
            train.update(s for _, s, _, _ in rows)
        elif train.intersection(s for _, s, _, _ in rows):
            raise ValueError("shared openings")
        result[key] = {
            h: summarize([(s, r, y) for a, s, r, y in rows if a == h], nets, temps[h])
            for h in HEROES
        }
    return result


if __name__ == "__main__":
    RESULT.write_text(encode(report()) + "\n")
