"""Offline alternative to the compression term. No retraining or policy input."""

import json
from collections import Counter, defaultdict
from itertools import groupby
from math import isclose, sqrt
from statistics import mean

from joy16_replay import strip, traces
from joy16_rewards import PACKAGE, load
from joy16_rewards import ROOT as PREVIOUS
from joy17_credit import payment
from joy17_cross import ROOT
from joyrm.joy16 import Joy16RewardModel
from joyrm.realized import timeline
from joyrm.wake import thin
from junction_data import write
from mesh_loop import inspect
from mesh_observe import strip as old
from pulse_reward import Pulse
from v9_collect import digest


def repeat_count(rapid, productive, cutoff):
    """Two extra productive returns of one original instance within three turns."""
    events = {
        (x["uid"], x["first"], x["draw"], x["play"]) for x in productive if x["extra"]
    }
    turns = defaultdict(dict)
    for x in rapid:
        key = (x["uid"], x["first"], x["draw"], x["play"])
        if x["extra"] and x["first"] > cutoff and key in events:
            turns[x["uid"]][x["play"]] = x["turn"]
    return max(
        (
            sum(t <= u <= t + 2 for u in group.values())
            for group in turns.values()
            for t in group.values()
        ),
        default=0,
    )


def candidate(b, f, rapid):
    audit = inspect(b)
    lo, n = b["original"]
    active = {}
    for p in timeline(b)[1].values():
        for j, a in p.events["burn"]:
            if a[1] != p.uid and a[1] in range(lo, lo + n):
                active.setdefault(a[1], j)
    if len(active) != f["active"]:
        raise ValueError("mismatch in distinct active burns")
    count = 0
    if active:
        cutoff = sorted(active.values())[(len(active) - 1) // 2]
        count = repeat_count(rapid, audit["conversion"]["paid"], cutoff)
    score = f["compression_score"] if count >= 2 else 0.0
    flow = f["flow"]
    direct = sqrt(f["active"] / n * flow["support"].get("exhaust", 0) / flow["budget"])
    return {
        "uses": count,
        "score": score,
        "alternative": max(direct, score),
        "strict": bool(audit["cycle"]),
        "last": audit["last"]["pool"],
    }


def score(g, r):
    values = [
        candidate(b, f, rh["rapid"])
        for b, f, rh in zip(
            g["bosses"].values(), r["mechanisms"], r["rhythm"], strict=True
        )
    ]
    q = r["rule16"]
    alt = mean(x["alternative"] for x in values)
    reward = payment(q["general"], dict(q["styles"], exhaust_cycle=alt))
    if reward > r["reward"] + 1e-10:
        raise ValueError("unintended increase")
    return reward, values


def audit():
    judge = Joy16RewardModel()
    table = load()
    summary = defaultdict(Counter)
    groups = defaultdict(list)
    # The ledger interleaves held streams before the extra training streams.
    # Payment indices count only training entries for each original root.
    paid = Counter()
    for split, key, i, train, g in traces(train_only=False):
        arm = "fit" if train else "held"
        h = key.split("-")[0]
        counter = summary[arm + "_" + h]
        r = judge.evaluate(g)
        if train:
            j = paid[split, key]
            if not isclose(r["reward"], table[split][key][j], abs_tol=1e-9):
                raise ValueError((split, key, i, j, "changed training reward"))
            paid[split, key] += 1
        alt = 0.0
        if g["won"]:
            alt, values = score(g, r)
            for q, f in zip(values, r["mechanisms"], strict=True):
                counter.update(
                    battles=1,
                    previous=f["compression_score"] > 0,
                    retained=q["score"] > 0,
                    strict=q["strict"],
                    strict_kept=q["strict"] and q["score"] > 0,
                )
        counter.update(
            runs=1,
            wins=g["won"],
            changed=r["reward"] - alt > 1e-10,
            drop=r["reward"] - alt,
        )
        if not train:
            pulse = Pulse(h)
            high = (
                g["won"] and pulse.target(thin(old(strip(g)))) >= pulse.reference["cut"]
            )
            groups[h, key, split].append(
                (i // 4, i % 4, g["won"], high, r["reward"], alt)
            )
    if paid != Counter(
        {(s, k): len(v) for s, block in table.items() for k, v in block.items()}
    ):
        raise ValueError("incomplete payments")
    # Pair different first moves only within the same random stream.
    for (h, _, _), items in groups.items():
        for _, block in groupby(items, lambda r: r[0]):
            rows = list(block)
            if [x[1] for x in rows] != list(range(4)):
                raise ValueError("bad continuation order")
            for a in rows:
                for b in rows:
                    if a[3] and b[2] and not b[3]:
                        tally = summary["pairs_" + h]
                        tally.update(pairs=1)
                        for name, j in (("original", 4), ("alternative", 5)):
                            tally[name] += float(a[j] > b[j]) + 0.5 * (a[j] == b[j])
    loop = json.loads((PREVIOUS / "loop.json").read_text())
    _, demo = score(loop, judge.evaluate(loop))
    if sum(x["pairs"] for key, x in summary.items() if key.startswith("pairs_")) != 109:
        raise ValueError("different holdout")
    write(
        ROOT / "cycle.json",
        {"judge": digest(PACKAGE), "summary": summary, "demo": demo},
    )
    print(dict(summary), demo)


if __name__ == "__main__":
    audit()
