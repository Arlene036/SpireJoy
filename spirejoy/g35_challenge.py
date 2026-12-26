"""Counterfactual boss and elite controls. Compare policies on identical first decisions."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode, identity
from g35_design import ARMS, OUT, PRE
from g35_eval import POLICIES, STREAM, collect, read
from g35_probe import BIN, REPEATS, replay
from joyrm.hard35 import damage
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

SHALLOW = range(125060000, 125060128)
FIELDS = ("clear", "damage", "turns", "joy", "late_lift")


def interval(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return None
    rng = np.random.default_rng(3319)
    m = x[rng.integers(0, len(x), size=(5000, len(x)))].mean(axis=1)
    return [float(x.mean()), *np.quantile(m, [0.025, 0.975]).tolist()]


def schedule():
    rows = read("pre")
    return [(h, s, 1) for h in HEROES for s in SHALLOW] + [
        (h, r["opening"], 2) for h in HEROES for r in rows[h] if r["act1"]
    ]


def sample(item):
    key, (h, s, act) = item
    g = replay(h, s, POLICIES[key])
    branches = g.pop("practice")
    natural = collect(PRE, h, s, STREAM)[1]
    if g != natural or "cap" in g:
        raise ValueError("main run changed")
    target = {}
    for k, trial in sorted(branches.items(), key=lambda kv: int(kv[0])):
        b = g["bosses"][k]
        if b["act"] != act or b["room"] in target:
            continue
        rows = []
        for _, _, result, events, view in trial[1:]:
            v = {"events": events, "observed": view, "boss": b["boss"]}
            full = scalar(credit(v, limit=window(v, True))[0])
            rows.append(
                [
                    int(result),
                    damage(v),
                    max(e[0] for _, e in events),
                    full,
                    full - scalar(credit(v)[0]),
                ]
            )
        if len(rows) != REPEATS:
            raise ValueError("stream count changed")
        target[b["room"]] = {"room_id": k, "enemy": b["boss"], "observations": rows}
    return [h, s, act, target]


def run(key, n):
    p = OUT / f"challenge-{key}.json"
    if p.exists():
        raise FileExistsError(p)
    check = identity(POLICIES[key])
    with ThreadPoolExecutor(n) as pool:
        rows = list(pool.map(sample, [(key, item) for item in schedule()]))
    if check != identity(POLICIES[key]):
        raise ValueError("changed policy")
    data = {
        "actor": check,
        "parent": identity(PRE),
        "source": digest(Path(__file__)),
        "runner": digest(BIN),
        "rows": rows,
    }
    p.write_text(encode(data))
    print(key, len(rows), sum(len(v[-1]) for v in rows), flush=True)


def grouped(key):
    d = json.loads((OUT / f"challenge-{key}.json").read_text())
    rows = d.pop("rows")
    if d != {
        "actor": identity(POLICIES[key]),
        "parent": identity(PRE),
        "source": digest(Path(__file__)),
        "runner": digest(BIN),
    }:
        raise ValueError("different run")
    outputs = defaultdict(dict)
    if [tuple(r[:3]) for r in rows] != schedule():
        raise ValueError("missing opening")
    for h, s, act, v in rows:
        for kind, obj in v.items():
            outputs[(h, str(act) + "_" + kind)][s, obj["room_id"], obj["enemy"]] = obj[
                "observations"
            ]
    return outputs


def paired(current, base):
    if not current or list(current) != list(base):
        raise ValueError("unpaired opening")
    c, b = [np.array(list(r.values()), dtype=float) for r in (current, base)]
    if (
        c.shape != b.shape
        or c.shape != (len(current), REPEATS, len(FIELDS))
        or not np.isfinite(c).all()
    ):
        raise ValueError("bad trials")
    diff = (c - b).mean(axis=1)
    return {
        "starts": len(c),
        "trials": len(c) * REPEATS,
        "wins": int(c[:, :, 0].sum()),
        "win_some": int((c[:, :, 0].sum(1) > 0).sum()),
        "mean": dict(zip(FIELDS, c.mean((0, 1)).tolist(), strict=True)),
        "vs_parent": {field: interval(diff[:, i]) for i, field in enumerate(FIELDS)},
    }


def report():
    base = grouped("pre")
    data = {"streams": REPEATS, "by_arm": {}, "binary": digest(BIN)}
    for k in ARMS:
        r = base if identity(POLICIES[k]) == identity(PRE) else grouped(k)
        if set(r) != set(base):
            raise ValueError("lost a condition")
        data["by_arm"][k] = {
            h: {t: paired(r[h, t], base[h, t]) for hero, t in base if hero == h}
            for h in HEROES
        }
    Path("results/graph35-challenge.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1], int(sys.argv[2]))
