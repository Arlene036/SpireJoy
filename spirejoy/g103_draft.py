"""Recheck graph dependence versus network learning on fixed, held-out draft menus."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import g100_bank as bank
from g26_eval import HEROES, encode
from g65_panel import paired
from g100_fresh import INDEX, jobs, load
from g103_counter import FIELDS, OUTCOMES, extend, replay, study
from v8_collect import digest

CACHE = Path("runs/g103/draft.npz")


def prepare(n):
    rows = [x for x in load() if x["depth"] == 10]
    tasks = [x for x in jobs() if x[4] == 10]
    if len(rows) != 128 or len({r["opening"] for r in rows}) != 128:
        raise ValueError("draft bank")
    with (
        TemporaryDirectory(dir="runs/g103") as dst,
        patch.multiple(bank, labels=extend, FIELDS=FIELDS, FOLDER=Path(dst)),
        ThreadPoolExecutor(n) as pool,
    ):
        groups = list(pool.map(replay, zip(tasks, rows, strict=True)))
    np.savez_compressed(
        CACHE, **{str(r["opening"]): v for r, v in zip(rows, groups, strict=True)}
    )
    print(len(groups))


def effects(Y, P, Q):
    values = []
    for y, p, q in zip(Y, P, Q, strict=True):
        if not y[:, :, 6].all():
            continue
        w, j, c, a, b, _, _, tail, peak = y.mean(0).T
        values.append(
            [
                float(p.argmax() != q.argmax()),
                float(abs(p - q).sum() / 2),
                *((p - q) @ np.stack([w, j, c, (c + a + b) / 3, tail, peak], 1)),
            ]
        )
    return {
        name: paired(col)
        for name, col in zip(
            ("switch", "tv", *OUTCOMES), np.asarray(values).T, strict=True
        )
    }


def report(n):
    import torch

    from g69_policy import policy
    from g97_nav import probabilities
    from g100_graph import trace
    from g103_audit import actor
    from g103_play import stamp

    torch.set_num_threads(1)
    rows = trace(n)
    scores = {}
    keys = ("fixed", "control", "full", "peak")
    with torch.no_grad():
        for k in keys:
            for gain in (0, 1, 4):
                net = actor(k)
                net.edges.mul_(gain)
                scores[k + str(gain)] = probabilities(
                    lambda b, e, m=net: policy(m, b, e, "split")[0],
                    rows,
                    verify=(k == "fixed" and gain == 1),
                )
            for i, r in enumerate(rows):
                cards = r["cls_kind"] == 17
                if (
                    np.ptp([scores[k + str(g)][i][cards].sum() for g in (0, 1, 4)])
                    > 2e-5
                ):
                    raise ValueError("take mass changed")
    with np.load(CACHE, allow_pickle=False) as z:
        outcomes = [z[str(r["opening"])] for r in rows]
    if any(
        not np.array_equal(r["returns"], v[:, :, :7])
        for r, v in zip(rows, outcomes, strict=True)
    ):
        raise ValueError("draft mismatch")
    pairs = [(k + str(i), k + str(j)) for i, j in ((1, 0), (4, 1)) for k in keys] + [
        (k + str(g), "control" + str(g)) for g in (0, 1) for k in ("full", "peak")
    ]
    stats = {}
    for h in ("both", *HEROES):
        ids = [i for i, r in enumerate(rows) if h in ("both", r["hero"])]
        y = [outcomes[i] for i in ids]
        stats[h] = dict(
            study(y),
            comparisons={
                a + "-" + b: effects(
                    y, [scores[a][i] for i in ids], [scores[b][i] for i in ids]
                )
                for a, b in pairs
            },
        )
    out = {
        "stats": stats,
        "source": digest(Path(__file__)),
        "actors": {k: stamp(k) for k in keys},
        "index": digest(INDEX),
        "dependencies": {
            k: digest(Path(k))
            for k in (
                "g100_graph.py",
                "g103_counter.py",
                "joyrm/paired103.py",
                "g100_bank.py",
                "g100_fresh.py",
                "g103_audit.py",
            )
        },
    }
    Path("results/graph103-draft.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    {"prepare": prepare, "report": report}[sys.argv[1]](int(sys.argv[2]))
