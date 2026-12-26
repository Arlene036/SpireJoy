"""Post-training held-out audits only. Treat rare draws as opportunities, not labels."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from g29_usage import name, vocab
from g30_eval import review
from g39_eval import POLICIES, read
from g39_play import collect
from g39_report import save
from g39_restart import NEW
from g39_restart import read as fresh

PAIRS = {"CORROSIVE_WAVE": "CorrosiveWave", "MASTER_PLANNER": "MasterPlanner"}


def first(g, card):
    for menu, n in zip(g["picks"], g["completed"], strict=True):
        kind, uid = menu[2][menu[3]]
        if kind == 17 and name(vocab()[uid][1]) == card:
            return n
    raise ValueError("missing pick")


def follow(b, card):
    low, n = b["original"]
    events = [e for _, (_, _, _, e) in b["events"]]
    played = [
        i
        for i, e in enumerate(events)
        if e[0] == "play" and e[2] == card and e[1] in range(low, low + n)
    ]
    if not played:
        return Counter()
    state = Counter(played=1)
    j = next(
        (
            i
            for i, e in enumerate(events)
            if i > played[0] and e[0] == "power" and e[3] and e[1] == PAIRS[card]
        ),
        None,
    )
    if j is None:
        return state
    state["installed"] = 1
    marked = set()
    for i in range(j + 1, len(events)):
        e = events[i]
        if (
            card == "CORROSIVE_WAVE"
            and e[0] == "draw"
            and not e[3]
            and any(
                k == "CorrosiveWave" and v > 0
                for _, powers in e[4]
                for k, _, v in powers
            )
        ):
            state["active_draw"] += 1
            following = events[i + 1 : i + 3]
            if (
                len(following) == 2
                and following[0][:2] == ["flash", "CorrosiveWave"]
                and following[1][:2] == ["power", "Poison"]
                and following[1][2] > 0
                and not following[1][3]
            ):
                state["wave_poison"] += 1
        if card == "MASTER_PLANNER":
            if e[:2] == ["flash", "MasterPlanner"] and i + 1 < len(b["observed"]):
                new = set(b["observed"][i + 1][1]) - set(b["observed"][i][1])
                state["marks"] += len(new)
                marked.update(new)
            if e[0] == "play" and e[3] and e[1] in marked:
                state["auto_after_mark"] += 1
    return state


def row(item):
    policy, r = item
    _, g = collect(policy, "Silent", r["opening"], r["stream"])
    if g["picks"] != r["picks"] or review(g) != r["review"]:
        raise ValueError("inconsistent episode")
    battles = [v for _, v in sorted(g["bosses"].items(), key=lambda t: int(t[0]))]
    ans = {}
    for card in PAIRS:
        if card not in r["usage"]:
            continue
        later = battles[first(g, card) :]
        cases = [follow(b, card) for b in later]
        freq = sum(cases, Counter())
        stats = Counter(acquired=1, with_later=int(bool(later)))
        for k, n in freq.items():
            stats[k + "_events"] = n
            stats[k + "_runs"] = int(n > 0)
        stats["repeated_payoff"] = int(
            any(v["wave_poison"] >= 2 or v["auto_after_mark"] >= 2 for v in cases)
        )
        ans[card] = stats
    return ans


def main(keys, n):
    policies = NEW | POLICIES
    dest = {}
    with ThreadPoolExecutor(n) as pool:
        for k in keys:
            rows = (
                fresh(k)["Silent"]
                if k in NEW
                else [r for p in (False, True) for r in read(k, p)["Silent"]]
            )
            if len(rows) != 2000:
                raise ValueError("wrong number of openings")
            jobs = [(policies[k], r) for r in rows if set(PAIRS) & set(r["usage"])]
            d = {c: Counter() for c in PAIRS}
            for result in pool.map(row, jobs):
                for c, counts in result.items():
                    d[c].update(counts)
            dest[k] = d
            print(k, d, flush=True)
    save("-cards" if keys != list(NEW) else "-cards-restart", dest)


if __name__ == "__main__":
    main(list(NEW) if sys.argv[1] == "restart" else list(POLICIES), int(sys.argv[2]))
