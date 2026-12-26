"""Independent event checks from human play. No scoring or policy dependencies on this file."""

import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from g26_eval import STREAM
from g30_rollout import collect
from g38_design import ARMS
from g38_eval import POLICIES, read
from g38_report import save
from joyrm.realized import timeline
from joyrm.settled30 import window
from v9_score import raw


def receipts(b):
    seq, plays = timeline(b)
    ends = {node for _, node, n in raw(b, window(b, True), True)["ledger"] if n > 0}
    hits = defaultdict(list)
    refill = set()
    zero = set()
    turns = defaultdict(set)
    for p in plays.values():
        if p.auto and p.source is not None:
            turns["trigger"].add(p.turn)
            for i, e in p.events["gain"]:
                refill.add(p.i)
                turns["refill"].add(p.turn)
                if seq[i][1][1] == e[1]:
                    zero.add(p.i)
                    turns["refill_zero"].add(p.turn)
        if p.auto:
            continue
        if p.turn <= 8 and any(e[5][0] == "self" for _, e in p.events["hit"]):
            hits[p.turn].append(p.cost)
        for src in p.funds & refill:
            if plays[src].turn != p.turn:
                continue
            turns["used"].add(p.turn)
            if p.i in ends:
                turns["settled"].add(p.turn)
                if src in zero:
                    turns["settled_zero"].add(p.turn)
    for t, costs in hits.items():
        if len(costs) >= 3:
            turns["triple"].add(t)
            if costs.count(0) >= 2:
                turns["free_chain"].add(t)
    seen = set(turns)
    for k in ("settled", "free_chain"):
        if k in turns:
            if b["cleared"]:
                seen.add(k + "_win")
                if b["room"] in ("elite", "boss"):
                    seen.add(k + "_hard_win")
            if len(turns[k]) >= 2:
                seen.add(k + "_repeat")
    return seen


def audit(job):
    k, h, r = job
    g = collect(POLICIES[k], h, r["opening"], STREAM)[1]
    if g["picks"] != r["picks"] or ("cap" in g) != bool(r["cap"]):
        raise ValueError("different playback")
    events = set().union(*(receipts(b) for b in g["bosses"].values()))
    for name, field in (
        ("triple", "triple"),
        ("trigger", "discard_auto"),
        ("settled", "discard_payoff"),
    ):
        if (name in events) != bool(r[field]):
            raise ValueError("changed event filter")
    return events


def inspect(k, pool):
    result = {}
    for h, rows in read(k).items():
        field = "triple" if h == "Ironclad" else "discard_auto"
        jobs = [(k, h, r) for r in rows if r[field]]
        c = Counter()
        for evidence in pool.map(audit, jobs):
            c.update(evidence)
        columns = (
            (
                "triple",
                "free_chain",
                "free_chain_win",
                "free_chain_hard_win",
                "free_chain_repeat",
            )
            if h == "Ironclad"
            else (
                "trigger",
                "refill",
                "used",
                "settled",
                "refill_zero",
                "settled_zero",
                "settled_win",
                "settled_hard_win",
                "settled_repeat",
            )
        )
        result[h] = {
            "n": len(rows),
            "replayed": len(jobs),
            **{col: c[col] for col in columns},
        }
    return result


def main(workers):
    with ThreadPoolExecutor(workers) as pool:
        data = {}
        for k in ("root", "joy", "pre", *ARMS):
            data[k] = inspect(k, pool)
            print(k, data[k], flush=True)
    save("-receipts", data)


if __name__ == "__main__":
    main(int(sys.argv[1]))
