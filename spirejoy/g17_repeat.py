"""Audit whether changing the combat executor flips the same ordering in both streams."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g17_refresh import (
    ARMS,
    DEST,
    LABELS,
    OPENINGS,
    REPS,
    ROLES,
    Joy17RewardModel,
    contrast,
    digest,
    payment,
    plan,
    read,
    write,
)


def repeat(old, new):
    changes = contrast(old, new, None)
    n = old.shape[1]
    i, j = np.triu_indices(n, 1)

    def directions(z):
        d = z[:, i, 2] - z[:, j, 2]
        return np.sign(np.where(np.abs(d) > 1e-8, d, 0))

    a, b = directions(old), directions(new)
    valid = (a != 0).all(0) & (b != 0).all(0)
    stable = valid & (a[0] == a[1]) & (b[0] == b[1])
    changes.update(
        strict_both=int(valid.sum()),
        stable=int(stable.sum()),
        repeated_flip=int((stable & (a[0] != b[0])).sum()),
        net=changes["gained"] - changes["lost"],
    )
    return changes


def bootstrap(paired):
    rng = np.random.default_rng(172)
    n = len(paired)
    keys = sorted(set().union(*paired) - {"conflicts", "margin"})
    data = np.array([[row[k] for k in keys] for row in paired], float)
    counts = data[rng.integers(n, size=(5000, n))].sum(1)
    cols = dict(zip(keys, np.vstack((data.sum(0), counts)).T, strict=True))

    def ratio(k, d):
        y = cols[d]
        if y[0] == 0:
            return None
        x = cols[k][y > 0] / y[y > 0]
        return [float(x[0]), *np.quantile(x[1:], [0.025, 0.975]).tolist()]

    return {
        "counts": {k: v[0] for k, v in cols.items()},
        "win": ratio("net", "streams"),
        "reward": ratio("reward", "streams"),
        "flipped": ratio("flips", "strict"),
        "different_best": ratio("disjoint_winners", "menus"),
        "stable_flip": ratio("repeated_flip", "stable"),
    }


def main():
    summary = json.loads(Path("results/graph17-refresh.json").read_text())
    if plan() != summary["plan"] or digest(DEST / "records.json") != summary["records"]:
        raise ValueError("unmatched replay")
    files = json.loads((DEST / "records.json").read_text())["pairs"]
    expected = [
        digest(DEST / f"{h}-{s}-{k}.gz") for s in OPENINGS for h in ROLES for k in ARMS
    ]
    if expected != files:
        raise ValueError("modified replay")
    judge = Joy17RewardModel()
    groups = {k: {s: Counter() for s in OPENINGS} for k in summary["summary"]}
    for h in ROLES:
        for seed in OPENINGS:
            tag = f"{h}-{seed}"
            labels = json.loads((LABELS / (tag + ".json")).read_text())["roots"]
            logs = {k: read(DEST / f"{tag}-{k}.gz")[1:] for k in ARMS}
            for idx, original in labels.items():
                scores = {"parent": np.array(original)}
                for k in ARMS:
                    selected = [
                        r
                        for r in logs[k]
                        if r["fork"][0] == int(idx) and r["fork"][2] in REPS
                    ]
                    if [(r["fork"][2], r["fork"][3]) for r in selected] != [
                        (j, i) for j in REPS for i in range(len(original[0]))
                    ]:
                        raise ValueError("arm order mismatch")
                    scores[k] = np.array([payment(r, judge) for r in selected]).reshape(
                        scores["parent"].shape
                    )
                for name, cell in groups.items():
                    x, y = name.split("-")
                    cell[seed].update(repeat(scores[y], scores[x]))
    report = {name: bootstrap(list(cell.values())) for name, cell in groups.items()}
    for name, row in report.items():
        for k in ("streams", "strict", "flips", "disjoint_winners", "gained", "lost"):
            if row["counts"][k] != sum(summary["summary"][name][h][k] for h in ROLES):
                raise ValueError("replay totals changed")
        print(name, row)
    write(Path("results/graph17-repeat.json"), report)


if __name__ == "__main__":
    main()
