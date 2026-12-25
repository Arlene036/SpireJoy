"""Is changing a greedy recommendation beneficial on *matched* stochastic continuations?

The root policy sees the same prefix in all four holdout conditions. Every legal action
has two paired stochastic suffixes. Selection, grouping and signs depend only on prefix
evidence. The terminal scorer never reads the graph.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g15_model import signal
from g21_collect import ARMS, OUT, ROLES, digest, read, write
from g21_data import receipt, validate
from g21_effects import KEYS, estimates


def selection(opts, raw, x, z):
    """Restore the greedy card vs skip decision before comparing within the mapped set."""
    i = int(np.argmax(raw))
    ids = [
        j for j, (k, v) in enumerate(opts) if k == 17 and str(v) in graph()["targets"]
    ]
    if i not in ids:
        return None
    j = max(ids, key=lambda a: z[a])
    support = signal(np.asarray(x))
    b = max(ids, key=lambda a: (support[a], raw[a]))
    return i, j, b if support[b] > support[i] + 1e-6 else i


def summarize(rows):
    if not rows:
        return {"clusters": 0, "menus": 0}
    x = np.asarray([np.mean(v, axis=0) for v in rows.values()])
    if x.shape[1] != 2 or x.shape[2] not in (1, 4):
        raise ValueError("invalid outcome columns")
    names = KEYS if x.shape[2] == 4 else ("start",)
    measures = {k: x[:, :, i] for i, k in enumerate(names)}
    if x.shape[2] == 4:
        measures.update(estimates(x))
    rng = np.random.default_rng(2129)
    index = rng.integers(len(x), size=(5000, len(x)))
    terms = {}
    for k, d in measures.items():
        ends = np.quantile(d[index].mean(1), [0.025, 0.975], axis=0)
        terms[k] = np.vstack([d.mean(0), ends]).T.tolist() if len(x) > 1 else None
    return {"clusters": len(rows), "menus": sum(map(len, rows.values())), "diff": terms}


def audit(h, labels, keys):
    counts = Counter()
    pairs = {k: defaultdict(list) for k in ("changed", "opposed", "blocked")}
    for s in ARMS[keys[0]][2]:
        tag = f"{h}-{s}"
        ref = labels[keys[0]][tag]
        path = OUT / keys[0] / (tag + ".gz")
        if digest(path) != ref["files"][0]:
            raise ValueError("mismatched prefix")
        g = read(path)[0]
        covered = set()
        for p, (_, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
            _, _, opts, _, idx = p
            key = str(idx)
            if key not in ref["roots"]:
                continue
            covered.add(key)
            sample = np.stack([labels[k][tag]["roots"][key] for k in keys], axis=-1)
            if sample.shape != (2, len(opts), 3, len(keys)):
                raise ValueError("unequal opportunities")
            win = sample[:, :, 0, 0]
            joy = sample[:, :, 2, 0]
            counts.update(
                roots=1,
                all_lose=int(not win.any()),
                all_win=int(win.all()),
                joy_varies=int(np.ptp(joy.mean(0)) > 0),
                win_varies=int(np.ptp(win.mean(0)) > 0),
            )
            sel = selection(opts, raw, x, z)
            if sel is None:
                continue
            i, j, b = sel
            mean = sample.mean(0)[:, [0, 2], :]
            if j != i:
                pairs["changed"][s].append(mean[j] - mean[i])
            if b != i:
                pairs["opposed"][s].append(mean[b] - mean[i])
                if j == i:
                    pairs["blocked"][s].append(mean[b] - mean[i])
        if covered != set(ref["roots"]):
            raise ValueError("missing observation")
    return {"counts": counts, **{k: summarize(v) for k, v in pairs.items()}}


def main(initial):
    keys = ("start",) if initial else KEYS
    for k in keys:
        validate(k)
    labels = {k: json.loads((OUT / k / "labels.json").read_text()) for k in keys}
    data = {h: audit(h, labels, keys) for h in ROLES}
    dest = Path(
        "results/graph21-initial-alignment.json"
        if initial
        else "results/graph21-alignment.json"
    )
    write(
        dest,
        {
            "diff_order": ["win", "return"],
            "arms": keys,
            "inputs": {k: digest(receipt(k)) for k in keys},
            "roles": data,
        },
    )
    for h, row in data.items():
        print(h, row["counts"], row["changed"])


if __name__ == "__main__":
    main("--initial" in sys.argv)
