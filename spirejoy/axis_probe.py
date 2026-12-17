"""Post-fit only. Are the same directed resource links productive after a reset?"""

from collections import Counter, defaultdict
from itertools import pairwise

from loom_probe import indexed_paths


def windows(fight, strict=False):
    """Return per-target positive damage windows, requiring an observed zero crossing."""
    packets, _ = indexed_paths(fight, strict)
    by_index = {i: (links, n) for i, links, n in packets}
    if len(by_index) != len(packets):
        raise ValueError("duplicate ledger packet")
    series = defaultdict(list)
    closed = set()
    for i, (t, _, _, event) in fight["events"]:
        if event[0] != "hit":
            continue
        _, target, before, after, *_ = event
        amount = max(0, before - max(after, 0))
        if not amount:
            continue
        rows = series[target]
        if not rows or target in closed:
            rows.append({"total": 0, "turn": t, "edges": set(), "parts": []})
            closed.discard(target)
        now = rows[-1]
        now["total"] += amount
        if i in by_index:
            links, n = by_index.pop(i)
            if n != amount:
                raise ValueError("damage mismatch")
            now["edges"].update(links)
            now["parts"].append((links, n))
        if after <= 0:
            closed.add(target)
    if by_index:
        raise ValueError("unmatched packet")
    return [rows for rows in series.values() if len(rows) > 1]


def compare(left, right):
    common = left["edges"] & right["edges"]
    amounts = [
        sum(n for edges, n in r["parts"] if edges & common) for r in (left, right)
    ]
    return common, amounts


def boundaries(game, strict=False):
    if not game["won"]:
        return
    for j, num in enumerate(sorted(game["bosses"], key=int)):
        boss = game["bosses"][num]
        for rows in windows(boss, strict):
            for i, (left, right) in enumerate(pairwise(rows)):
                yield (boss["boss"], i, len(rows)), j, left, right


def audit(games, strict=False):
    """All eligible wins. Compare with later windows from other wins on the same encounter."""
    groups = defaultdict(list)
    counts = Counter(
        wins=0,
        eligible=0,
        repeat=0,
        positive=0,
        transitions=0,
        matched=0,
        cross=0,
        cross_trials=0,
    )
    for idx, game in enumerate(games):
        counts["wins"] += int(game["won"])
        present = success = False
        for key, _, left, right in boundaries(game, strict):
            present = True
            groups[key].append((idx, left, right))
            counts["transitions"] += 1
            matched = bool(left["edges"] & right["edges"])
            success |= matched
            counts["matched"] += matched
            counts["positive"] += bool(left["edges"] and right["edges"])
        counts["eligible"] += present
        counts["repeat"] += success
    for seq in groups.values():
        for i, left, _ in seq:
            for j, _, right in seq:
                if i != j:
                    counts["cross_trials"] += 1
                    counts["cross"] += bool(left["edges"] & right["edges"])
    return dict(counts)
