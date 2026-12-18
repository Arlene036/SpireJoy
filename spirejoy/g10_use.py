"""Audit local graph changes, setup and linked play in held-out wins only."""

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from g6_run import graph
from g9_collect import ROLES, read, write
from g9_use import evidence, inspect, opportunities
from g10_run import KEYS, OUT, TEST
from g10_sim import validate
from joyrm.joy13 import strength_delta
from joyrm.joy16 import Joy16RewardModel
from joyrm.realized import timeline

DEST = Path("results/graph10-use.json")
PROBE = Path("results/graph10-links.json")


def changes(table, on, off, idx):
    a, b = [table[k][idx].argmax(1) for k in (on, off)]
    links = table["neighbors"][idx]
    take = links[np.arange(len(idx)), a]
    prior = links[np.arange(len(idx)), b]
    return {
        "n": len(idx),
        "changes": int((a != b).sum()),
        "between": int(((a != b) & (a != 3) & (b != 3)).sum()),
        "to_skip": int(((a == 3) & (b != 3)).sum()),
        "from_skip": int(((a != 3) & (b == 3)).sum()),
        "gained": int((take & ~prior).sum()),
        "lost": int((prior & ~take).sum()),
        "net": int(take.sum() - prior.sum()),
    }


def fixed_effects():
    from kg_panel import fixed

    pairs = [
        ("early", "cut"),
        ("strong", "strongcut"),
        ("boost", "cut"),
        ("quad", "cut"),
        ("strong", "strongoff"),
        ("early", "off"),
        ("late", "lateoff"),
        ("reverse", "early"),
        ("strongreverse", "strong"),
        ("strongoff", "lateoff"),
        ("off", "lateoff"),
        ("strong", "boost"),
        ("equal", "boost"),
    ]
    heroes = np.array([h for h, *_ in fixed()])
    out = {}
    with np.load(OUT / "fixed.npz") as table:
        for role in (*ROLES, "all"):
            idx = (
                np.flatnonzero(heroes == role)
                if role != "all"
                else np.arange(len(heroes))
            )
            out[role] = {
                on + "-" + off: changes(table, on, off, idx) for on, off in pairs
            }
    write(PROBE, out)


def growth(b, flow):
    """Report playing a non-hitting enabler before a supported hit on a later turn."""
    _, plays = timeline(b)
    measured = strength_delta(b, flow)
    src = {str(g["index"]): g for g in flow["grants"] if g["kept"]}
    result = Counter(boss=1, grant=int(bool(src)))
    delayed = set()
    exact = set()
    for hit in flow["hits"]:
        for source in hit["sources"]:
            card = plays[src[source]["play"]]
            when = b["events"][int(source)][1][0]
            if card.events["hit"] or when >= plays[hit["play"]].turn:
                continue
            delayed.add(hit["hit"])
            if hit["hit"] in measured:
                exact.add(hit["hit"])
    result.update(
        later=int(bool(delayed)),
        with_comparison=int(bool(exact)),
        later_hits=len(delayed),
        matched_hits=len(exact),
    )
    return result


def runs(g, judge, catalog):
    audit = inspect(g, catalog)
    if not g["won"]:
        return audit
    clean = {k: v for k, v in g.items() if k != "kg"}
    result = judge.evaluate(clean)
    relevant = set()
    for change, take, _, pairs in opportunities(g, catalog):
        if change and take:
            relevant.update(pairs)
    credited = set()
    for b, flow in zip(g["bosses"].values(), result["growth_flow"], strict=True):
        audit.update(growth(b, flow))
        credited.update(evidence(b)[2] & relevant)
    audit["distinct_changed_paid"] = len(credited)
    return audit


def main():
    fixed_effects()
    catalog = graph()
    judge = Joy16RewardModel()
    out = {k: {h: Counter() for h in ROLES} for k in KEYS}
    for i, s in enumerate(TEST):
        for h in ROLES:
            for actor in KEYS:
                f = OUT / actor / f"{h}-{s}.gz"
                if "--follow" in sys.argv:
                    for _ in range(7200):
                        if f.exists():
                            break
                        time.sleep(1)
                (g,) = read(f)
                out[actor][h].update(runs(g, judge, catalog))
        print(i + 1, flush=True)
    for k in KEYS:
        validate(k)
    write(DEST, out)


if __name__ == "__main__":
    main()
