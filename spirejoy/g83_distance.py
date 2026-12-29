"""Out-of-fold draft scoring at floor-one starts and restored positions.

Keep the first reward of a fresh run separate from late draft positions.
The sampled menus and policy vary during training. These are diagnostics.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g81_bank import BANK
from g81_reach import OUT, read
from g83_play import BASE, KEYS, PRE, STEPS
from g83_repeat import means
from v8_collect import digest


def origin(rows):
    groups = {}
    for r in rows:
        for at, a, f, _, _ in r["best"]["gates"]:
            groups.setdefault(r["opening"], []).append((at, a, f))
    return groups


def phase(row, bank):
    a = row["act"]
    if row["phase"] == "draft":
        return "start"
    _, act, f = next(g for g in reversed(bank[row["opening"]]) if g[0] <= row["at"])
    if a != act:
        raise ValueError("prefix mismatch")
    if a == 3:
        return "final"
    return str(a) + ("l" if f >= (11 if a == 1 else 26) else "e")


def analyze(x):
    v = means(x)
    w, j, d = v.transpose(2, 0, 1)[:3]
    out = {}

    def pick(y):
        high = np.isclose(y, y.max(1, keepdims=True), atol=1e-10, rtol=0)
        return high / high.sum(1, keepdims=True)

    for k, t in (("J", j), ("W", w), ("D", d)):
        centered = t - t.mean(1, keepdims=True)
        out[k + "_changes"] = int(np.ptp(t.mean(0)) > 0)
        out[k + "_joint"] = int(all(np.ptp(g) > 0 for g in t))
        out[k + "_cross"] = float((centered[0] * centered[1]).mean())
        out[k + "_total"] = float((centered**2).mean())
    diff = pick(j + w + d) - pick(j + w)
    out["bonus_changes"] = float(np.any(diff != 0, axis=1).mean())
    for k, t in (("J", j), ("W", w), ("D", 10 * d)):
        out["change_" + k] = float(np.mean(np.sum(diff * t[::-1], axis=1)))
    return out


def stats(rows):
    sums = {k: sum(x[k] for _, x in rows) for k in rows[0][1]}
    groups = defaultdict(list)
    for i, x in rows:
        groups[i].append(x)
    out = {"menus": len(rows), "openings": len(groups)}
    for k in ("D", "J", "W"):
        total = sums[k + "_total"]
        out[k] = {
            "different": sums[k + "_changes"],
            "both": sums[k + "_joint"],
            "agreement": sums[k + "_cross"] / total if total else None,
        }
    # Pool within opening first to avoid treating repeated prefixes as independent.
    for k in ("bonus_changes", "change_D", "change_J", "change_W"):
        out[k] = paired([np.mean([x[k] for x in group]) for group in groups.values()])
    return out


def run(arm, bank):
    p = BASE / arm / "train.jsonl"
    rows = list(map(json.loads, p.read_text().splitlines()))
    if len(rows) != STEPS:
        raise ValueError("unfinished")
    groups = {h: defaultdict(list) for h in HEROES}
    for r in rows[PRE:]:
        for x in r["outcomes"]:
            groups[x["hero"]][phase(x, bank)].append((x["opening"], analyze(x)))
    return {
        "history": digest(p),
        "heroes": {h: {k: stats(v) for k, v in d.items()} for h, d in groups.items()},
    }


def main():
    bank = origin(read())
    doc = {
        "code": digest(Path(__file__)),
        "bank": digest(BANK),
        "reach": digest(OUT),
        "arms": {k: run(k, bank) for k in KEYS},
    }
    Path("results/graph83-distance.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
