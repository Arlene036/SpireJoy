"""Terminal scoring of productive plays enabled by refreshing the hand.

No card type, player action labels, player HP, deck size, pick, skip, or policy.
Payoff is temporal evidence, not counterfactual credit for individual plays.
"""

import json
from collections import Counter
from math import sqrt
from pathlib import Path

import numpy as np

from pulse_reward import REFERENCE, Pulse
from switch_reward import normalize
from v9_collect import digest
from v9_score import finish_play, raw

KNOTS = Path(__file__).with_name("results") / "tempo-knots.json"


def fight(boss):
    """Count realized refreshes before each effective hit or spent block.

    An extra draw or an active discard followed by automatic execution
    can renew a play once. Clear pending identities on enemy action.
    """
    events = boss["events"]
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    used = Counter()
    for i, _, amount in graph["ledger"]:
        if events[i][1][3][0] == "incoming":
            used[i] += amount
    stats = Counter()
    active = []
    refresh = Counter()
    damage = Counter()
    block = Counter()
    total = 0
    current = None
    ready = set()
    discarded = set()
    stopped = False
    for i, (turn, _, _, e) in events:
        tag = e[0]
        if current != turn:
            current = turn
            ready.clear()
            discarded.clear()
            stopped = False
        if tag == "enemy":
            stopped = True
            ready.clear()
            discarded.clear()
        if tag == "finish":
            finish_play(active, graph["nodes"], e[1])
        elif tag == "play":
            uid = e[1]
            auto = e[3] and uid in discarded
            if turn > 0 and not stopped and (uid in ready or auto):
                refresh[turn] += 1
                stats["via_auto" if auto else "via_draw"] += 1
            discarded.discard(uid)
            ready.discard(uid)
            active.append(i)
        elif tag in ("gen", "draw", "discard", "burn"):
            uid = e[1]
            ready.discard(uid)
            discarded.discard(uid)
            if tag == "draw" and not e[3]:
                ready.add(uid)
            if tag == "discard" and active and graph["nodes"][active[-1]] != uid:
                discarded.add(uid)
        k = refresh[turn]
        mass = k / (k + 2)
        if tag == "hit":
            amount = max(0, e[2] - max(e[3], 0))
            total += amount
            if k and amount:
                damage[turn] += mass * amount
                if not e[4]:
                    stats["other_dealer_loss"] += amount
        elif tag == "incoming" and used[i]:
            block[turn] += mass * used[i]
    if total <= 0:
        raise ValueError("no observed opponent damage")
    values = sorted(
        (min(1, (v + min(v, block[t])) / total) for t, v in damage.items()),
        reverse=True,
    )
    a, b = (values + [0.0, 0.0])[:2]
    score = 0.35 * sqrt(a) + 0.65 * sqrt(min(1.0, 2 * b))
    stats.update(
        turns=len(values),
        repeat=int(len(values) >= 2),
        deep=int(any(refresh[t] >= 3 for t in damage)),
    )
    return score, dict(stats)


def observe(game):
    if type(game["won"]) is not bool:
        raise ValueError("missing outcome")
    if not game["won"]:
        return 0.0, {}
    if len(game["bosses"]) != 2:
        raise ValueError("incomplete outcome")
    results = [fight(b) for b in game["bosses"].values()]
    x, y = sorted(r[0] for r in results)
    stats = Counter()
    for _, events in results:
        stats.update(events)
    stats["recurring"] = int(stats["repeat"] > 0)
    stats["both"] = int(stats["repeat"] == 2)
    return 0.65 * y + 0.35 * x, dict(stats)


def calibrate(*, measure=observe):
    from v9_collect import CAL, PARENT, ROLES, ROOT, read, weights
    from video_rules_audit import check_manifest

    folder = ROOT / "cal"
    manifest = check_manifest(folder, "cal", CAL)
    if manifest[1:] != [digest(p) for p in weights(PARENT)]:
        raise ValueError("wrong calibration checkpoint")
    ref = json.loads(REFERENCE.read_text())
    report = {"base": digest(REFERENCE), "roles": {}}
    for role in ROLES:
        seen = []
        for seed in CAL:
            (g,) = read(folder / f"{role}-{seed}.gz")
            if g["won"]:
                seen.append(measure(g)[0])
        if len(seen) != ref["roles"][role]["wins"]:
            raise ValueError("calibration wins changed")
        report["roles"][role] = {
            "wins": len(seen),
            "quantiles": np.quantile(seen, [0.1, 0.5, 0.9]).tolist(),
        }
    return report


class Tempo:
    def __init__(self, role):
        d = json.loads(KNOTS.read_text())
        if d["base"] != digest(REFERENCE):
            raise ValueError("changed calibration source")
        self.q = d["roles"][role]["quantiles"]
        self.base = Pulse(role)

    def target(self, game):
        s = self.base.target(game)
        e = normalize(observe(game)[0], self.q)
        return max(s, e)


if __name__ == "__main__":
    print(json.dumps(calibrate(), indent=2, allow_nan=False))
