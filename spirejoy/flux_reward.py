"""Match terminal credit for immediate redraws and recurrent delayed output.

The second component is computed from passive telemetry on the training games
only. A trajectory, all legal logits and selected actions stay unchanged.
"""

from collections import defaultdict
from math import sqrt

from loom_reward import payout
from relay_trace import bind, recurrent


def possible(boss):
    """Cheap necessary condition for recurrence, using the original thin log."""
    last = {t: i for i, (t, _, _, a) in boss["events"] if t and a[0] == "finish"}
    seen = defaultdict(set)
    for i, (t, _, _, a) in boss["events"]:
        if (
            t in last
            and i > last[t]
            and a[0] == "hit"
            and not a[4]
            and a[2] > max(0, a[3])
        ):
            seen[a[1]].add(t)
    return any(len(turns) > 1 for turns in seen.values())


def delayed(boss):
    total = sum(
        max(0, e[2] - max(0, e[3])) for _, (*_, e) in boss["events"] if e[0] == "hit"
    )
    packets = bind(boss)
    count = recurrent(packets)
    if not total or not 0 <= count <= total or (count and not possible(boss)):
        raise ValueError("bad outcome budget")
    return sqrt(count / total)


def term(game):
    if type(game["won"]) is not bool:
        raise ValueError("missing terminal outcome")
    if not game["won"]:
        return 0.0
    if len(game["bosses"]) != 2:
        raise ValueError("incomplete final encounters")
    a, b = sorted(map(delayed, game["bosses"].values()))
    return 0.35 * a + 0.65 * b


def terminal(original, extra):
    w, r, q, v = original
    if not (0 <= extra <= w) or r != payout(w, q, v):
        raise ValueError("invalid run score")
    return payout(w, q, max(v, extra))
