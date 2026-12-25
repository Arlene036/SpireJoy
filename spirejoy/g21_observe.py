"""Boss evidence on held-out wins only. No feedback into either the learner or the judge."""

from collections import Counter, defaultdict
from pathlib import Path

from g14_cycle import cycle
from g21_collect import read, write
from g21_run import EXTRA, FOLDER, MAIN, ROLES, TEST
from joyrm.realized import timeline
from v9_score import raw


def turns(events, plays, ledger, original):
    """Count turns, not event volume. Only causal links supported by the simulator ledger."""
    lo, n = original
    valid = range(lo, lo + n)
    hits = set()
    absorbed = set()
    for j, i, amount in ledger:
        if i not in plays or amount <= 0:
            continue
        turn, _, _, effect = events[j][1]
        if effect[0] == "incoming":
            absorbed.add(i)
        elif effect[0] == "hit" and effect[5][0] == "self" and plays[i].turn == turn:
            hits.add(i)
    stages = defaultdict(set)
    seen = {}
    burns = []
    for i, p in plays.items():
        if p.auto and p.source is not None and p.seen("gain"):
            stages["refund"].add(p.turn)
        for j in p.funds:
            src = plays[j]
            if not (
                src.auto
                and src.source is not None
                and src.turn == p.turn
                and src.seen("gain")
                and 0 <= src.end < i
            ):
                continue
            stages["used"].add(p.turn)
            if p.seen("block"):
                stages["created_block"].add(p.turn)
            if i in hits:
                stages["actual_hit"].add(p.turn)
            if i in absorbed:
                stages["used_block"].add(p.turn)
            if i in hits or i in absorbed:
                stages["effective"].add(p.turn)
        burns.extend(j for j, a in p.events["burn"] if a[1] in valid and a[1] != p.uid)
        if p.auto or p.generated or i not in hits or p.uid not in valid or p.end <= i:
            continue
        key = (p.turn, p.uid, p.key)
        previous = seen.get(key)
        if previous is not None and previous < i:
            stages["repeat"].add(p.turn)
            if any(j < i for j in burns):
                stages["repeat_after_burn"].add(p.turn)
            if any(
                previous < j < i and a[0] == "draw" and a[1] == p.uid
                for j, (_, _, _, a) in events
            ):
                stages["repeat_after_draw"].add(p.turn)
        seen[key] = p.end
    return Counter({k: len(v) for k, v in stages.items()})


def observe(b):
    events, plays = timeline(b)
    f = raw(b, k=max(t for _, (t, *_) in events), detail=True)
    return turns(events, plays, f["ledger"], b["original"])


def summarize(games):
    total = Counter()
    for g in games:
        total.update(starts=1)
        if not g["won"]:
            continue
        if len(g["bosses"]) != 2:
            raise ValueError("incomplete evidence")
        game = Counter()
        for b in g["bosses"].values():
            stats = observe(b)
            game.update(stats)
            pool = cycle(b)
            total.update({"cycle_" + k: v for k, v in pool.items()})
        total.update(wins=1)
        total.update({"turns_" + k: v for k, v in game.items()})
        total.update({"wins_" + k: 1 for k, v in game.items() if v})
    return total


def main():
    from g21_eval import check

    locks = check()
    data = {}
    for k in locks:
        seeds = TEST if k in MAIN else EXTRA
        data[k] = {
            h: summarize(read(FOLDER / k / f"{h}-{s}.gz")[0] for s in seeds)
            for h in ROLES
        }
    write(Path("results/graph21-observe.json"), {"locks": locks, "cells": data})


if __name__ == "__main__":
    main()
