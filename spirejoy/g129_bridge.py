"""Evaluation-only. Follow a carried card across two observed turn boundaries."""

from collections import Counter, defaultdict

from joyrm.settled30 import window
from v9_score import raw

MOVES = {"draw", "discard", "play", "gen", "burn", "finish"}


def receipt(b):
    return measure(b, raw(b, window(b, True), True))


def measure(b, path):
    # Zone indices are exclusive event boundaries. Never infer retention just
    # because the same ID appears on each side of a reshuffle.
    events = b["events"]
    by_turn = defaultdict(list)
    for j, t, (hand, _, _, stack, _) in b["zones"]:
        if not stack and t > 0:
            by_turn[t].append((j, set(hand)))
    result = Counter()
    productive = defaultdict(set)
    damage = Counter()
    for i, node, value in path["ledger"]:
        t, _, _, a = events[i][1]
        if a[0] != "hit" or value <= 0:
            continue
        damage[t] += value
        queue = [node]
        while queue:
            n = queue.pop()
            if events[n][1][0] == t and n not in productive[t]:
                productive[t].add(n)
                queue.extend(path["parents"][n])
    for t, points in by_turn.items():
        if t + 1 not in by_turn:
            continue
        result["windows"] += 1
        a, left = points[-1]
        bidx, right = by_turn[t + 1][0]
        if not 0 <= a <= bidx <= len(events):
            raise ValueError("nonmonotonic observation")
        carry = left & right
        for _, (_, _, _, event) in events[a:bidx]:
            if event[0] in MOVES:
                carry.discard(event[1])
        result["low_then_peak"] += int(damage[t] <= 10 and damage[t + 1] >= 60)
        if not carry:
            continue
        result["carry"] += 1
        played = set()
        for i in range(bidx, len(events)):
            turn, _, _, e = events[i][1]
            if turn != t + 1:
                break
            if e[0] == "play" and not e[3] and e[1] in carry:
                played.add(i)
            if e[0] in MOVES:
                carry.discard(e[1])
        paid = bool(played & productive[t + 1])
        result.update(
            manual=int(bool(played)),
            productive=int(paid),
            peak=int(paid and damage[t + 1] >= 60),
            low_paid_peak=int(paid and damage[t] <= 10 and damage[t + 1] >= 60),
        )
    return result
