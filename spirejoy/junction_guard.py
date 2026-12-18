"""Post-fit test for repeated enemy damage around a blocked incoming hit.

Observer order is a necessary condition for this proxy, never a claim about
damage causality. No status, card or relic name is tested or exported.
"""

from collections import Counter, defaultdict

from junction_trial import DEV, verify
from pulse_reward import Pulse
from v9_collect import ROLES, read


def window(events):
    # Strictly after a recorded enemy move, and before any new card or potion.
    turns = defaultdict(set)
    packets = Counter()
    out = Counter()
    enemy = None
    for j, (i, (t, _, _, e)) in enumerate(events):
        if j != i:
            raise ValueError("nonsequential event index")
        if e[0] == "enemy":
            enemy = t
        if e[0] in ("play", "potion", "finish", "draw"):
            enemy = None
        if e[0] == "hit":
            loss = max(0, e[2] - max(0, e[3]))
            out["damage"] += loss
            if enemy != t or not t or j == 0 or j + 1 >= len(events) or not loss:
                continue
            left, right = events[j - 1][1], events[j + 1][1]
            if (
                left[0] != t
                or right[0] != t
                or left[3][0] != "flash"
                or right[3][0] != "incoming"
                or right[3][1] <= 0
            ):
                continue
            # Identity equality only within the fight. A single multi-hit move
            # cannot satisfy the distinct-turn condition.
            key = left[3][1]
            turns[key].add(t)
            packets[key] += loss
            out["packets"] += 1
    out["matched"] = sum(packets.values())
    out["repeat"] = sum(v for k, v in packets.items() if len(turns[k]) >= 2)
    if not 0 <= out["repeat"] <= out["matched"] <= out["damage"]:
        raise ValueError("inconsistent event totals")
    return out


def collect(tag, *, check=verify, dev=DEV):
    p, _ = check(tag)
    groups = {}
    for role in ROLES:
        rule = Pulse(role)
        total = Counter()
        for s in dev:
            (g,) = read(p / f"{role}-{s}.gz")
            if not g["won"]:
                continue
            row = Counter()
            for boss in g["bosses"].values():
                row.update(window(boss["events"]))
            share = row["repeat"] / row["damage"]
            high = rule.target(g) >= rule.reference["cut"]
            total.update(row)
            total.update(
                wins=1,
                any=int(row["matched"] > 0),
                repeated=int(share > 0),
                ten_percent=int(share >= 0.1),
                repeat_high=int(share > 0 and high),
                ten_high=int(share >= 0.1 and high),
            )
        groups[role] = dict(total)
    return groups
