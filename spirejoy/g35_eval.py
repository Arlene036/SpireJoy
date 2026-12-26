"""Paired tests. Recompute both Joy windows and identify score saturation."""

import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g30_rollout import collect
from g32_eval import lock as reference
from g34_eval import METRICS as PRIOR
from g34_eval import measurements
from g35_design import ARMS, OUT, PRE, STEPS, TEST
from joyrm.settled30 import credit, scalar, trace, window
from v8_collect import digest
from v9_score import raw

POLICIES = {k: OUT / k / f"step{STEPS}" for k in ARMS}
POLICIES["pre"] = PRE
METRICS = (*PRIOR, "complete_j", "late_lift", "late_only", "hard_count", "lost_long")
RETEST = [*range(125503000, 125503500), *range(125701000, 125701500)]


def lock(key):
    actual = identity(POLICIES[key])
    if actual != json.loads((POLICIES[key].parent / "complete.json").read_text()):
        raise ValueError("checkpoint changed")
    base = reference("pre")
    base["model"] = actual
    for src in (
        "g33_eval.py",
        "g34_eval.py",
        "g34_window.py",
        "g35_design.py",
        "g35_eval.py",
    ):
        base["source"][src] = digest(Path(src))
    return base


def peaks(b):
    limit = window(b, True)
    ticks = trace(b, limit=limit)[0]
    by_turn = Counter()
    for i, _, n in [*raw(b, limit, True)["ledger"], *ticks]:
        t, _, _, e = b["events"][i][1]
        if e[0] == "hit":
            by_turn[t] += n
    return max(by_turn.values(), default=0)


def battle(b):
    a, _ = credit(b)
    limit = window(b, True)
    f = credit(b, limit=limit)[0] if limit > 8 else a
    if any(f[k] < v for k, v in a.items()):
        raise ValueError("full scoring lost evidence")
    delta = scalar(f) - scalar(a)
    x = Counter(
        fights=1,
        later=int(limit > 8),
        increase=int(delta > 1e-9),
        increment=delta,
        won=int(b["cleared"]),
        lost_long=int(limit > 8 and not b["cleared"]),
        eight=scalar(a),
        full=scalar(f),
        long_lift_loss=delta * int(not b["cleared"]),
    )
    for k in a:
        x[k + "_lift"] = f[k] - a[k]
        x[k + "_cap"] = int(f[k] == 1)
    if b["room"] == "boss":
        peak = peaks(b)
        if abs(min(peak / 60, 1) - f["burst"]) > 1e-7:
            raise ValueError("peak mismatch")
        x.update(
            peak=peak,
            double_cap=int(peak >= 120),
            log_burst=min(1, math.log1p(peak / 50) / math.log(21)),
        )
    return x


def timing(g):
    data = Counter()
    for b in g["bosses"].values():
        x = battle(b)
        data.update(x)
        if b["room"] in ("elite", "boss"):
            data.update({b["room"] + "_" + k: v for k, v in x.items()})
    n = max(data["fights"], 1)
    return {
        "settled": data,
        "complete_j": data["full"] / n,
        "late_only": int(data["increase"] > 0),
        "late_lift": data["increment"] / n,
        "hard_count": data["elite_fights"] + data["boss_fights"],
        "lost_long": data["lost_long"],
    }


def replay(job):
    key, h, s = job
    r, g = collect(POLICIES[key], h, s, STREAM)
    v = measurements(h, r, g)
    v.update(timing(g))
    if v["cap"] or abs(v["complete_j"] - v["extended"] - v["late_lift"]) > 1e-8:
        raise ValueError("mismatched windows or capped run")
    return v


def jobs(key, confirm):
    return [(key, h, s) for s in (RETEST if confirm else TEST) for h in HEROES]


def file(key, confirm):
    return OUT / (("replicate-" if confirm else "test-") + key + ".jsonl")


def read(key, confirm=False):
    with file(key, confirm).open() as f:
        header = json.loads(next(f))
        rows = list(map(json.loads, f))
    if header != lock(key) or [(key, r["hero"], r["opening"]) for r in rows] != jobs(
        key, confirm
    ):
        raise ValueError("changed input")
    return {h: [r for r in rows if r["hero"] == h] for h in HEROES}


def run(key, workers, confirm=False):
    start = lock(key)
    path = file(key, confirm)
    if path.exists():
        read(key, confirm)
        return
    temp = path.with_suffix(".tmp")
    with ThreadPoolExecutor(workers) as pool, temp.open("x") as f:
        print(encode(start), file=f)
        for n, r in enumerate(pool.map(replay, jobs(key, confirm)), 1):
            print(encode(r), file=f)
            if n % 500 == 0:
                print(key, n, flush=True)
    if start != lock(key):
        raise ValueError("changed policy")
    temp.replace(path)


if __name__ == "__main__":
    for k in sys.argv[2:]:
        run(k, int(sys.argv[1]))
