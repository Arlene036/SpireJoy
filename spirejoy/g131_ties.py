"""Audit the out-of-stream value of breaking progress ties. Evaluation only."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import encode
from g65_panel import paired
from g131_fork import mark, records
from v8_collect import digest


def top(x):
    p = x >= x.max() - 1e-9
    return p / p.sum()


def contrast(y):
    v = np.asarray(y)
    if (
        v.ndim != 4
        or v.shape[:2] != (2, 4)
        or v.shape[2] < 2
        or v.shape[-1] != 8
        or not np.isfinite(v).all()
    ):
        raise ValueError("bad grid")
    q = v[..., :6].reshape(*v.shape[:3], 2, 3) @ np.array([0.3, 0.4, 0.3])
    progress, both = q.mean((0, 1)).T
    flat = np.ptp(progress) < 1e-9
    rows = []
    for train, test in ((q[:, :2], q[:, 2:]), (q[:, 2:], q[:, :2])):
        p, j = train.mean((0, 1)).T
        tie = top(p)
        if (tie > 0).sum() < 2:
            continue
        improved = top(np.where(tie > 0, j, -np.inf))
        # Comparing only ties that could actually be broken. No held outcomes in selection.
        if np.array_equal(improved, tie):
            continue
        pref = improved - tie
        diff = pref @ test.mean((0, 1))
        rows.append([pref @ j, *diff, 2 * diff[1] - diff[0]])
    return {
        "flat": int(flat),
        "joint_flat": int(np.ptp(both) < 1e-9),
        "new_signal": int(flat and np.ptp(both) >= 1e-9),
        "halves": len(rows),
        "values": np.mean(rows, axis=0).tolist() if rows else None,
    }


def summarize(rows):
    valid = [r["values"] for r in rows if r["halves"]]
    return {
        "menus": len(rows),
        "eligible": len(valid),
        **{
            k: sum(r[k] for r in rows)
            for k in ("flat", "joint_flat", "new_signal", "halves")
        },
        "lift": {
            k: paired(list(xs))
            for k, xs in zip(
                ("in_sample", "progress", "joint", "realization"),
                zip(*valid, strict=True),
            )
        },
    }


def main():
    out = {
        "source": {
            str(p): digest(Path(p))
            for p in ("g131_ties.py", "g65_panel.py", mark("train"), mark("hold"))
        }
    }
    for split in ("train", "hold"):
        cells = defaultdict(list)
        for r in records(split):
            cells[r["hero"] + "/" + r["tag"]].append(contrast(r["values"]))
        out[split] = {k: summarize(v) for k, v in cells.items()}
        for k, v in out[split].items():
            print(split, k, v["eligible"], v["lift"].get("joint"))
    Path("results/graph131-ties.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
