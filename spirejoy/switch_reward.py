"""Terminal-only overlap in realized resource transfers between the final bosses.

Card type equality is used only within a run. There is no name lookup, vocabulary,
policy call, deck snapshot, residual health, human action or viewer label here.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from pulse_reward import REFERENCE, Pulse
from v9_score import raw

KNOTS = Path(__file__).with_name("results") / "switch-knots.json"


def shares(boss):
    """Return two sub-distributions with the same total linked damage fraction."""
    events = boss["events"]
    graph = raw(boss, k=max(1, max(e[0] for _, e in events)), detail=True)
    total = sum(max(0, e[2] - max(e[3], 0)) for _, (*_, e) in events if e[0] == "hit")
    if total <= 0:
        raise ValueError("missing enemy loss")
    drivers, payoffs = Counter(), Counter()
    for i, sink, damage in graph["ledger"]:
        if events[i][1][3][0] != "hit":
            continue
        stack = list(graph["parents"][sink])
        seen = set()
        suppliers = set()
        while stack:
            j = stack.pop()
            if j in seen:
                continue
            seen.add(j)
            stack.extend(graph["parents"][j])
            if graph["nodes"][j] != graph["nodes"][sink]:
                suppliers.add(events[j][1][3][2])
        if suppliers:
            part = damage / total
            payoffs[events[sink][1][3][2]] += part
            for key in sorted(suppliers):
                drivers[key] += part / len(suppliers)
    if not np.isclose(drivers.total(), payoffs.total()) or drivers.total() > 1 + 1e-9:
        raise ValueError("linked packet counted twice")
    return drivers, payoffs


def overlap(game):
    if type(game["won"]) is not bool:
        raise ValueError("missing terminal outcome")
    if not game["won"]:
        return 0.0, 0.0
    if len(game["bosses"]) != 2:
        raise ValueError("missing final combat")
    a, b = map(shares, game["bosses"].values())
    return tuple(min(1.0, (u & v).total()) for u, v in zip(a, b, strict=True))


def calibrate():
    from v9_collect import CAL, PARENT, ROLES, ROOT, digest, read, weights
    from video_rules_audit import check_manifest

    folder = ROOT / "cal"
    manifest = check_manifest(folder, "cal", CAL)
    if manifest[1:] != [digest(f) for f in weights(PARENT)]:
        raise ValueError("changed calibration source")
    base = json.loads(REFERENCE.read_text())
    out = {"calibration": digest(REFERENCE), "roles": {}}
    for role in ROLES:
        rows = []
        for s in CAL:
            (g,) = read(folder / f"{role}-{s}.gz")
            if g["won"]:
                rows.append(overlap(g))
        if len(rows) != base["roles"][role]["wins"]:
            raise ValueError("calibration mismatch")
        vals = np.mean(rows, axis=1)
        out["roles"][role] = {
            "wins": len(rows),
            "zero": int(sum(vals == 0)),
            "quantiles": np.quantile(vals, [0.1, 0.5, 0.9]).tolist(),
        }
    return out


def normalize(value, quantiles):
    """Match the old normalization at the median and upper decile. Zero stays zero."""
    _, median, q90 = quantiles
    if not (0 < median < q90 < 1 and 0 <= value <= 1):
        raise ValueError("invalid overlap or calibration")
    return float(np.interp(value, [0, median, q90, 1], [0, 0.5, 0.85, 1]))


class Relay:
    def __init__(self, role):
        from v9_collect import digest

        d = json.loads(KNOTS.read_text())
        if d["calibration"] != digest(REFERENCE):
            raise ValueError("changed terminal score")
        self.reference = d["roles"][role]["quantiles"]
        self.base = Pulse(role)

    def consistency(self, g):
        return normalize(sum(overlap(g)) / 2, self.reference)

    def target(self, g):
        return 0.6 * self.base.target(g) + 0.4 * self.consistency(g)


if __name__ == "__main__":
    print(json.dumps(calibrate(), indent=2, allow_nan=False))
