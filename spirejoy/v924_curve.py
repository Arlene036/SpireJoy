"""Reduce early saturation while holding all event attribution rules fixed."""

from collections import Counter

from v923_effect import encounter


def smooth(base, peak):
    if not 0 <= base <= 1 or not isinstance(peak, int) or peak < 0:
        raise ValueError("invalid score or activation count")
    return base + (1 - base) * (1 - 2.0 ** (-peak)) / 4


def measure(game, table, role, counts=None):
    counts = Counter() if counts is None else counts
    counts["runs"] += 1
    if not game["won"]:
        return 0.0, 0.0
    if len(game["bosses"]) != 2:
        raise ValueError("both boss scores required")
    hard, soft = 0.0, 0.0
    counts["wins"] += 1
    for boss in game["bosses"].values():
        base, original, facts = encounter(boss, table, role)
        peak = facts["peak"]
        revised = smooth(base, peak)
        counts.update(
            score_full_sum=base / 2,
            encounters=1,
            turns=max(row[0] for _, row in boss["events"]),
            beyond_cap=int(peak > 2),
            beyond_cap_with_room=int(peak > 2 and base < 1),
            changed_encounters=int(original != revised),
            with_evidence=int(peak > 0),
        )
        counts.update(facts["observed"])
        hard += original / 2
        soft += revised / 2
    counts.update(
        score_effect_sum=hard, score_curve_sum=soft, changed_wins=int(hard != soft)
    )
    return hard, soft
