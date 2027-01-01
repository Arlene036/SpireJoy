"""Matched exploration, forced-action opportunity and out-of-stream action selection."""

from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

import g122_collect as collect
from g26_eval import HEROES, encode
from g65_panel import paired
from g122_forks import FIELDS, MARK, read
from g122_salt import ROOT, switch
from v8_collect import digest


def crossfit(v, a, p):
    v = np.asarray(v, dtype=float)
    if (
        v.shape != (3, len(p))
        or not np.isin(v, [0, 1]).all()
        or not np.isclose(sum(p), 1)
        or min(p) < 0
    ):
        raise ValueError("expected three matched streams")
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    scores = v.sum(axis=0) - v
    tied = scores == scores.max(1, keepdims=True)
    selected = (v * tied).sum(1) / tied.sum(1)
    return [float(selected.mean()), float(v[:, a].mean()), float((v @ p).mean())]


def position(rows):
    failed = [(v, a) for t, v, a, p in rows if not t["facts"]["clear"]]
    score = np.array([crossfit(v, a, p) for t, v, a, p in rows])
    return {
        "n": len(rows),
        "branches": sum(v.size for t, v, a, p in rows),
        "failed": len(failed),
        "any_clear": sum(int(v.max()) for v, a in failed),
        "factual_clear": sum(int(v[:, a].max()) for v, a in failed),
        "matched_rescue": sum(int(np.any(v.max(1) > v[:, a])) for v, a in failed),
        "actionable": sum(int(np.any(np.ptp(v, axis=1))) for t, v, a, p in rows),
        "extreme": sum(int(max(p) >= 0.995) for _, _, _, p in rows),
        "selected": score[:, 0].mean(),
        "factual": score[:, 1].mean(),
        "policy": score[:, 2].mean(),
        "delta_policy": paired(score[:, 0] - score[:, 2]),
        "delta_factual": paired(score[:, 0] - score[:, 1]),
    }


def training(blocks):
    out = {}
    for tag, i in (("fixed", 0), ("varied", 1)):
        groups = [q[i] for q in blocks]
        clears = [sum(v["clear"] for v in x) for x in groups]
        keys = [len({encode(t["offsets"][0]) for t in x}) for x in groups]
        out[tag] = {
            "n": len(groups),
            "continuations": sum(map(len, groups)),
            "cleared": sum(clears),
            "won": sum(t["won"] for x in groups for t in x),
            "varied_first": sum(k > 1 for k in keys),
            "unique_first": fmean(keys),
            "mixed": sum(0 < n < collect.REPS for n in clears),
            "always": sum(n == collect.REPS for n in clears),
        }
    flips = [
        np.array([v["clear"] for v in z]) - np.array([v["clear"] for v in y])
        for y, z in blocks
    ]
    out.update(
        gained=sum(int((d > 0).sum()) for d in flips),
        lost=sum(int((d < 0).sum()) for d in flips),
        delta=paired([d.mean() for d in flips]),
    )
    return out


def report():
    a = list(collect.gather())
    with switch():
        b = list(collect.gather())
    entries = defaultdict(list)
    for (t, x), (u, y) in zip(a, b, strict=True):
        if t != u or len(x) != len(y) or any(v["cap"] for v in [*x, *y]):
            raise ValueError("mismatched continuations")
        entries[t["hero"]].append((x, y))
    data = defaultdict(list)
    for t, k, r, _ in read():
        x = r["results"]
        if not x[:, :, FIELDS.index("matched")].all():
            raise ValueError("different fights")
        data[t["hero"], k].append(
            (t, x[:, :, FIELDS.index("clear")], r["a"], r["prob"])
        )
    return {
        "sources": {
            str(p): digest(p)
            for p in (
                Path(__file__),
                MARK,
                collect.ROOT / "complete.json",
                ROOT / "complete.json",
            )
        },
        "training": {h: training(entries[h]) for h in HEROES},
        "positions": {
            h: {k: position(data[h, k]) for k in ("start", "middle", "last")}
            for h in HEROES
        },
    }


if __name__ == "__main__":
    Path("results/graph122-diagnostic.json").write_text(encode(report()) + "\n")
