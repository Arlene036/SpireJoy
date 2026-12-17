"""Terminal rules for the two A10 bosses. Only measured simulator events enter."""

import itertools
import json
from collections import Counter, defaultdict
from functools import lru_cache
from math import sqrt
from pathlib import Path

import numpy as np

from v9_score import finish_play, raw
from video_rules import encounter

AXES = ("burst", "chain", "return", "opening", "sustain", "conversion", "repeat_window")


def conversion(boss, total):
    """Find a short window where resource transfers actually paid out.

    Count a paid packet once even in a diamond. A burn is associated with its
    play only if a different instance left during that play. The evidence is
    temporal and does not identify a power or give delayed damage a source.
    """
    events = boss["events"]
    trace = raw(boss, k=max(e[0] for _, e in events), detail=True)
    nodes, parents = trace["nodes"], trace["parents"]
    stack = []
    converted = set()
    for i, (_, _, _, a) in events:
        if a[0] == "play":
            stack.append(i)
        elif a[0] == "finish":
            finish_play(stack, nodes, a[1])
        elif a[0] == "burn" and stack and a[1] != nodes[stack[-1]]:
            converted.add(stack[-1])

    @lru_cache(None)
    def support(p):
        path = {p}
        todo = [p]
        while todo:
            for q in parents[todo.pop()]:
                if q not in path:
                    path.add(q)
                    todo.append(q)
        ids = {nodes[q] for q in path}
        if len(ids) > 1 or path & converted:
            return ids
        return set()

    dealt, used = Counter(), Counter()
    components = defaultdict(set)
    for i, p, amount in trace["ledger"]:
        ids = support(p)
        if not ids:
            continue
        t, _, _, e = events[i][1]
        components[t].update(ids)
        if e[0] == "hit":
            dealt[t] += amount
        else:
            used[t] += amount

    # Damage anchors each window. Block must actually be spent, and contributes
    # at most as much as damage. No gain from stalling for additional windows.
    impact = {}
    for t in dealt:
        for start in (max(1, t - 1), t):
            damage = dealt[start] + dealt[start + 1]
            defense = min(damage, used[start] + used[start + 1])
            breadth = len(
                components.get(start, set()) | components.get(start + 1, set())
            )
            impact[start] = sqrt(
                min(1.0, (damage + defense) / total) * breadth / (breadth + 2)
            )
    # Require a distinct second window for evidence of a recurring engine.
    best = max(impact.values(), default=0.0)
    repeat = max(
        (min(x, y) for t, x in impact.items() for u, y in impact.items() if u >= t + 2),
        default=0.0,
    )
    return best, repeat


def measure(game):
    if type(game["won"]) is not bool:
        raise ValueError("boolean outcome required")
    if not game["won"]:
        return None
    if len(game["bosses"]) != 2:
        raise ValueError("incomplete boss logs")
    rows = []
    for boss in game["bosses"].values():
        row = encounter(boss)
        row["conversion"], row["repeat_window"] = conversion(boss, row["total"])
        rows.append(row)
    return {
        k: 0.65 * max(r[k] for r in rows) + 0.35 * min(r[k] for r in rows) for k in AXES
    }


def raw_styles(x):
    """Three alternatives. A single strong style can carry the run."""
    if set(x) != set(AXES) or not all(0 <= v <= 1 for v in x.values()):
        raise ValueError("incomplete profile")
    burst, chain, reuse, opening, sustain, peak, repeat = (x[k] for k in AXES)
    finale = 0.80 * burst + 0.20 * peak
    engine = 0.45 * reuse + 0.35 * peak + 0.20 * repeat
    combo = 0.50 * peak + 0.25 * chain + 0.15 * sustain + 0.10 * opening

    return [finale, engine, combo]


def norm_styles(raw, knots):
    if len(raw) != 3 or len(knots) != 3:
        raise ValueError("expected three styles")
    out = []
    for value, points in zip(raw, knots, strict=True):
        x = [0.0, *points, 1.0]
        if (
            len(x) != 5
            or not all(a < b for a, b in itertools.pairwise(x))
            or not 0 <= value <= 1
        ):
            raise ValueError("invalid calibration")
        out.append(float(np.interp(value, x, [0, 0.15, 0.50, 0.85, 1.0])))
    return out


def combine(styles):
    if len(styles) != 3 or not all(0 <= v <= 1 for v in styles):
        raise ValueError("invalid styles")
    return 0.70 * max(styles) + 0.10 * sum(styles)


REFERENCE = Path(__file__).with_name("results") / "pulse-knots.json"


class Pulse:
    """Simulated reference quantiles are fixed before training."""

    def __init__(self, role):
        self.reference = json.loads(REFERENCE.read_text())["roles"][role]

    def score(self, x):
        return combine(norm_styles(raw_styles(x), self.reference["knots"]))

    def target(self, game):
        x = measure(game)
        return self.score(x) if x else 0.0


def calibrate():
    from v9_collect import CAL, PARENT, ROLES, ROOT, digest, read, weights
    from video_rules_audit import check_manifest

    src = ROOT / "cal"
    manifest = check_manifest(src, "cal", CAL)
    if manifest[1:] != [digest(p) for p in weights(PARENT)]:
        raise ValueError("unexpected reference")
    result = {"manifest": manifest, "starts_per_role": len(CAL), "roles": {}}
    for role in ROLES:
        data = []
        for s in CAL:
            (game,) = read(src / f"{role}-{s}.gz")
            x = measure(game)
            if x:
                data.append(raw_styles(x))
        knots = np.quantile(data, [0.1, 0.5, 0.9], axis=0).T.tolist()
        scaled = [norm_styles(x, knots) for x in data]
        result["roles"][role] = {
            "wins": len(data),
            "knots": knots,
            "before": np.bincount(np.argmax(data, 1), minlength=3).tolist(),
            "after": np.bincount(np.argmax(scaled, 1), minlength=3).tolist(),
            "cut": float(np.quantile([combine(v) for v in scaled], 0.75)),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(calibrate(), indent=2, allow_nan=False))
