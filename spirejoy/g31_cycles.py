"""Recheck traces flagged by a short active pool, with a separate delayed-payoff audit."""

from collections import Counter
from pathlib import Path

from g14_cycle import cycle
from g31_eval import HEROES, POLICIES, STREAM, collect, encode, lock, read
from g31_rollout import ARMS
from g31_stages import FRESH, register
from joyrm.realized import timeline
from joyrm.settled30 import credit, scalar


def detail(b):
    events, plays = timeline(b)
    first, n = b["original"]
    ids = range(first, first + n)
    burn = min(
        j
        for p in plays.values()
        for j, a in p.events["burn"]
        if a[1] in ids and a[1] != p.uid
    )
    cut = next(
        i
        for i, t, z in b["zones"]
        if t and not z[3] and i > burn and 0 < sum(map(len, z[:3])) <= 8
    )
    times = Counter()
    turns = []
    for j, p in plays.items():
        if p.auto or p.generated or p.uid not in ids or j >= p.end:
            continue
        if any(a[5][0] == "self" and a[2] > max(0, a[3]) for _, a in p.events["hit"]):
            turns.append(p.turn)
            if j >= cut:
                times[p.uid] += 1
    return Counter(
        short=1,
        cleared=int(b["cleared"]),
        eventual_hit=int(bool(times)),
        twice_after=int(max(times.values(), default=0) > 1),
        redrawn=int(
            any(
                j >= cut and e[0] == "draw" and e[1] in ids
                for j, (_, _, _, e) in events
            )
        ),
    ), max(turns, default=0)


def main():
    register()
    summary = {}
    for k in (*FRESH, *ARMS):
        data = read("pre" if k == "win" and lock("win") == lock("pre") else k)
        totals = {h: Counter() for h in HEROES}
        limits = []
        for h in HEROES:
            for r in data[h]:
                if not (r["audit"].get("compressed") or r["cap"]):
                    continue
                _, g = collect(POLICIES[k], h, r["opening"], STREAM)
                if (
                    g["picks"] != r["picks"]
                    or g["floor"] != r["floor"]
                    or bool(r["cap"]) != ("cap" in g)
                ):
                    raise ValueError("changed trajectory")
                count = 0
                for b in g["bosses"].values():
                    x = cycle(b)
                    if x["compressed"]:
                        count += 1
                        row, last = detail(b)
                        totals[h].update(row)
                        if "cap" in g and not b["cleared"]:
                            limits.append(
                                {
                                    "role": h,
                                    "ceiling": g["cap"][0],
                                    "turns": b["turns"],
                                    "audit": x,
                                    "last_manual_turn": last,
                                    "score": scalar(credit(b)[0]),
                                }
                            )
                if count != r["audit"].get("compressed", 0):
                    raise ValueError("different observations")
        summary[k] = {
            "short_pools": totals,
            "limits": limits,
            "model": lock(k)["model"],
        }
    Path("results/graph31-cycles.json").write_text(encode(summary) + "\n")


if __name__ == "__main__":
    main()
