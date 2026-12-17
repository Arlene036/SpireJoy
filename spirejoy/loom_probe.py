"""Post-training only. Does a supply relationship persist between encounters?"""

from collections import Counter
from statistics import fmean

from horizon_reward import split
from loom_reward import Loom
from v9_score import raw

FIELDS = (
    "paired_bosses",
    "persistent",
    "emerged",
    "reused",
    "both_share",
    "retained_pair",
    "retained_share",
)


def indexed_paths(fight, exclude_created=False):
    """Return effective-hit packets tagged with same-turn ordered card-type links."""
    events = fight["events"]
    graph = raw(fight, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    links = {}
    created = set()
    stop = {}
    total = 0
    for i, (turn, _, _, e) in events:
        if e[0] == "gen":
            created.add(e[1])
        if e[0] == "enemy":
            stop.setdefault(turn, i)
        if e[0] == "hit":
            total += max(0, e[2] - max(e[3], 0))
        if e[0] != "play":
            continue
        links[i] = set()
        if not turn or turn in stop:
            continue
        for parent in graph["parents"][i]:
            if events[parent][1][0] != turn:
                continue
            links[i].update(links[parent])
            source = events[parent][1][3][2]
            if source != e[2] and (
                not exclude_created
                or (graph["nodes"][parent] not in created and e[1] not in created)
            ):
                links[i].add((source, e[2]))
    packets = []
    for i, node, amount in graph["ledger"]:
        t, _, _, e = events[i][1]
        if (
            e[0] == "hit"
            and amount > 0
            and links[node]
            and t == events[node][1][0]
            and i < stop.get(t, len(events))
        ):
            packets.append((i, links[node], amount))
    if sum(a for _, _, a in packets) > total:
        raise ValueError("duplicated hit")
    return packets, total


def paths(fight, exclude_created=False):
    indexed, total = indexed_paths(fight, exclude_created)
    packets = [(links, amount) for _, links, amount in indexed]
    return set().union(*(links for links, _ in packets)), packets, total


def trace(game, exclude_created=False):
    if not game["won"]:
        return [], 0.0
    prefix, bosses = split(game)
    if len(prefix) < 6:
        raise ValueError("overlapping early and late fights")
    left, right = (paths(b, exclude_created) for b in bosses)
    both = left[0] & right[0]
    if not both:
        return [], 0.0

    def union(fights):
        return set().union(*(paths(b, exclude_created)[0] for b in fights))

    early = union(prefix[:3])
    late = union(prefix[-3:])
    rows = [(a, b, (a, b) in early, (a, b) in late) for a, b in sorted(both)]
    # One unit of damage can have multiple supporting pairs. Never sum over pairs.
    share = min(
        sum(v for keys, v in packets if keys & both) / total
        for _, packets, total in (left, right)
    )
    return rows, share


def observe(start, values, role, games):
    rule = Loom(role)
    counts = Counter()
    for row, g in zip(start, games, strict=True):
        w, r, _, loop = rule.terms(g)
        if w != row["win"]:
            raise ValueError("misordered evaluation")
        links, share = trace(g)
        strict, portion = trace(g, True)
        flags = {
            "retained_pair": any(t for _, _, _, t in strict),
            "paired_bosses": bool(links),
            "persistent": any(t for _, _, _, t in links),
            "emerged": any(t and not e for _, _, e, t in links),
            "reused": loop > 0,
        }
        counts.update({k: int(v) for k, v in flags.items()})
        counts["persistent_high"] += int(flags["persistent"] and row["high"])
        counts["reused_high"] += int(flags["reused"] and row["high"])
        row.update(
            rule_return=r,
            both_share=share,
            retained_share=portion,
            **{k: float(v) for k, v in flags.items()},
        )
    values["link_counts"] = counts
    for key in ("rule_return", *FIELDS):
        values["per_start"][key] = fmean(row[key] for row in start)
        values["means_won"][key] = fmean(row[key] for row in start if row["win"])
