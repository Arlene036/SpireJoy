"""Post-fit diagnostics for output after the last play in a turn.

There is no card or status lookup. A time interval cannot establish what
caused a hit. These checks never modify the terminal score or the policy.
"""

from collections import Counter
from statistics import fmean

from cascade_reward import transfers
from loom_probe import FIELDS as TRACE
from loom_probe import observe as observe_links
from v9_score import raw

FIELDS = (*TRACE, "outside_share", "tail_share", "large_tail", "refill_tail")


def gaps(events, traced, refreshed):
    """Count a packet only once. Require a completed play and no later play this turn."""
    last = {}
    refills = Counter()
    for i, (t, _, _, e) in events:
        if t > 0 and e[0] in ("play", "finish"):
            last[t] = i
        if i in refreshed:
            refills[t] += 1
    tail = Counter()
    total = linked = 0
    for i, (t, _, _, e) in events:
        if e[0] != "hit":
            continue
        amount = max(0, e[2] - max(0, e[3]))
        total += amount
        if i in traced:
            linked += amount
        elif t in last and i > last[t] and events[last[t]][1][3][0] == "finish":
            tail[t] += amount
    if not total or not 0 <= tail.total() <= total - linked <= total:
        raise ValueError("missing or duplicate damage")
    return {
        "loss": total,
        "outside": total - linked,
        "tail": tail.total(),
        "windows": [[t, n, refills[t]] for t, n in sorted(tail.items()) if n],
    }


def examine(boss):
    events = boss["events"]
    graph = raw(boss, k=max(1, max(r[0] for _, r in events)), detail=True)
    traced = {i for i, _, _ in graph["ledger"] if events[i][1][3][0] == "hit"}
    _, refresh = transfers(events, graph)
    return gaps(events, traced, refresh)


def summary(game):
    if not game["won"]:
        return []
    return [examine(game["bosses"][i]) for i in sorted(game["bosses"], key=int)]


def aggregate(checks):
    if not checks:
        return dict.fromkeys(FIELDS[len(TRACE) :], 0.0)
    if len(checks) != 2:
        raise ValueError("missing bosses")
    windows = [(n / x["loss"], refill) for x in checks for _, n, refill in x["windows"]]
    return {
        "outside_share": fmean(x["outside"] / x["loss"] for x in checks),
        "tail_share": fmean(x["tail"] / x["loss"] for x in checks),
        "large_tail": float(any(z >= 0.1 for z, _ in windows)),
        "refill_tail": float(any(z >= 0.1 and r >= 2 for z, r in windows)),
    }


def observe(start, values, role, games):
    logs = list(games)
    observe_links(start, values, role, logs)
    for row, g in zip(start, logs, strict=True):
        row.update(aggregate(summary(g)))
    for field in FIELDS[len(TRACE) :]:
        values["per_start"][field] = fmean(r[field] for r in start)
        values["means_won"][field] = fmean(r[field] for r in start if r["win"])
    values["gaps"] = {
        f: int(sum(r[f] for r in start)) for f in ("large_tail", "refill_tail")
    }
    values["gaps"]["refill_high"] = sum(
        int(r["high"] and r["refill_tail"]) for r in start
    )
