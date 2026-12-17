"""Descriptive audits of late bursts and sustained packets. Never a reward."""

from collections import Counter

from pulse_reward import Pulse


def shapes(boss):
    """Player-marked enemy losses divided by all enemy losses in the same log."""
    total = 0
    losses = Counter()
    hits = Counter()
    for _, (turn, _, _, event) in boss["events"]:
        if event[0] != "hit":
            continue
        n = max(0, event[2] - max(event[3], 0))
        total += n
        if event[4] and n > 0 and turn > 0:
            losses[turn] += n
            hits[turn] += 1
    if total <= 0:
        raise ValueError("empty damage log")
    flags = set()
    for turn, n in losses.items():
        if 2 * n >= total:
            flags.add("early" if turn <= 2 else "late")
    if sum(5 * n >= total and hits[t] >= 3 for t, n in losses.items()) >= 2:
        flags.add("sustained")
    return flags


def audit(role, games):
    rule = Pulse(role)
    d = Counter()
    for g in games:
        if not g["won"]:
            continue
        high = int(rule.target(g) >= rule.reference["cut"])
        flags = set().union(*(shapes(b) for b in g["bosses"].values()))
        for tag in ("wins", *sorted(flags or {"other"})):
            d[tag] += 1
            d[tag + "_high"] += high
    return d
