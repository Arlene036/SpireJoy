"""Recompute all fork scores, including failures, with no graph or action metadata."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g11_eval import wait_for
from g15_data import payment
from g16_overlap import PACKAGE
from g17_data import REPS, split_rows, validate
from g18_collect import (
    ARMS,
    OUT,
    ROLES,
    TRAIN,
    choose,
    digest,
    plan,
    read,
    verify,
    write,
)
from joyrm.joy17 import Joy17RewardModel
from prism_cache import stream
from v9_data import decode


def receipt(k):
    return Path(f"results/graph18-data-{k}.json")


def label(src, s, h, judge):
    g, *lines = read(src)
    indices = choose(g, h, s)
    verify(g, lines, indices)
    rng = stream(s ^ (0x9ABA60F if h == "Silent" else 0x1EDC344) ^ 0x41ED7AC5)
    streams = {(i, r): next(rng) for i in indices for r in REPS}
    y = defaultdict(list)
    counts = Counter(starts=1, wins=int(g["won"]), roots=len(indices))
    for b, rows in split_rows(lines, decode(src.with_suffix(".tail"))):
        idx, _, r, _, _ = b["fork"]
        counts["draft_checks"] += validate(b, rows, streams[idx, r])
        y[idx].append(payment(b, judge))
        counts.update(
            branches=1,
            sampled_checks=len(rows),
            branch_wins=int(b["won"]),
            caps=int(bool(b.get("cap"))),
        )
    roots = {i: np.array(values).reshape(2, -1, 3).tolist() for i, values in y.items()}
    counts["legal"] = sum(len(a[0]) for a in roots.values())
    return {
        "roots": roots,
        "counts": counts,
        "natural": payment(g, judge),
        "files": [digest(src.with_suffix(ext)) for ext in (".gz", ".bin", ".tail")],
    }


def manifest(k):
    folder = OUT / k
    return {
        "source": digest(Path(__file__)),
        "validation": digest(Path("g17_data.py")),
        "plan": digest(OUT / "plan.json"),
        "inputs": digest(folder / "inputs.json"),
        "labels": digest(folder / "labels.json"),
        "reward": digest(PACKAGE),
    }


def paired_prefix(row, ref):
    # JSON stores action indices used as keys as strings. In memory they are ints.
    return (
        row["natural"] == ref["natural"]
        and row["files"][1] == ref["files"][1]
        and {str(i) for i in row["roots"]} == set(ref["roots"])
        and len(row["roots"]) == len(ref["roots"])
    )


def main():
    if json.loads((OUT / "plan.json").read_text()) != plan():
        raise ValueError("plan drift")
    rm = Joy17RewardModel()
    for k in ARMS:
        folder = OUT / k
        labels = {}
        totals = {h: Counter() for h in ROLES}
        for s in TRAIN:
            for h in ROLES:
                tag = f"{h}-{s}"
                src = folder / (tag + ".gz")
                wait_for(src)
                row = label(src, s, h, rm)
                totals[h].update(row["counts"])
                labels[tag] = row
            print(k, s, len(labels), flush=True)
        wait_for(folder / "inputs.json")
        if {j: z["files"] for j, z in labels.items()} != json.loads(
            (folder / "inputs.json").read_text()
        ):
            raise ValueError("changed collection")
        if k == "stale":
            prior = json.loads((OUT / "guide" / "labels.json").read_text())
            for tag, row in labels.items():
                ref = prior[tag]
                if not paired_prefix(row, ref):
                    raise ValueError("inequivalent treatment")
        write(folder / "labels.json", labels)
        write(receipt(k), {"inputs": manifest(k), "totals": totals})
        print(k, totals, flush=True)


if __name__ == "__main__":
    main()
