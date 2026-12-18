"""Which term changed the ordering of two wins? Held simulator outcomes only."""

import json
from collections import Counter, defaultdict
from itertools import combinations, permutations
from statistics import mean

from joy14_rewards import ROOT, TERMS
from joyrm.joy13 import payment
from joyrm.joy14 import Joy14RewardModel
from joyrm.wake import thin
from junction_data import write
from mesh_observe import strip
from mesh_replay import traces
from pulse_reward import Pulse
from v9_collect import ROLES
from wake_rewards import held

PARTS = (*TERMS, "styles")
FULL = 2 ** len(PARTS) - 1


def mixture(receipt):
    old, new = receipt["rule13"], receipt["rule14"]
    result = [
        payment(
            **{k: (new if mask & (1 << i) else old)[k] for i, k in enumerate(PARTS)}
        )["reward"]
        for mask in range(FULL + 1)
    ]
    if result[0] != receipt["previous_reward"] or result[-1] != receipt["reward"]:
        raise ValueError("endpoint mismatch")
    return result


def changes(totals):
    """Exact Shapley attribution of an aggregate change in concordant pair count."""
    contributions = defaultdict(list)
    for seq in permutations(range(len(PARTS))):
        mask = 0
        for i in seq:
            end = mask | (1 << i)
            contributions[PARTS[i]].append(totals[end] - totals[mask])
            mask = end
    result = {k: mean(v) for k, v in contributions.items()}
    if abs(sum(result.values()) - (totals[FULL] - totals[0])) > 1e-7:
        raise ValueError("non-additive attribution")
    return result


def main():
    judge = Joy14RewardModel()
    reference = json.loads((ROOT / "held.json").read_text())
    rows = defaultdict(list)
    pulse = {h: Pulse(h) for h in ROLES}
    gs = ((k, g) for _, k, _, train, g in traces() if not train)
    for ((k, i), prior), (key, g) in zip(held(), gs, strict=True):
        if k != key or strip(g) != prior:
            raise ValueError("different menu")
        h = key.split("-")[0]
        if not g["won"]:
            rows[h, k, i].append(None)
            continue
        p = pulse[h]
        high = p.target(thin(prior)) >= p.reference["cut"]
        receipt = judge.evaluate(g)
        fs = receipt["mechanisms"]
        rows[h, k, i].append(
            (
                high,
                mixture(receipt),
                sum(f["tokens"][2] for f in fs) / sum(f["damage"] for f in fs),
            )
        )
    result = {}
    for hero in ROLES:
        counts = Counter()
        totals = Counter()
        for (h, _, _), runs in rows.items():
            if h != hero:
                continue
            for j in range(0, len(runs), 4):
                for a, b in combinations(filter(None, runs[j : j + 4]), 2):
                    if a[0] == b[0]:
                        continue
                    yes, no = (a, b) if a[0] else (b, a)
                    agree = [
                        0.5 if x == y else float(x > y)
                        for x, y in zip(yes[1], no[1], strict=True)
                    ]
                    totals.update(dict(enumerate(agree)))
                    counts.update(
                        n=1,
                        lost=int(agree[0] > agree[-1]),
                        gained=int(agree[-1] > agree[0]),
                        higher_blade_lost=int(agree[0] > agree[-1] and yes[2] > no[2]),
                    )
        ref = reference["options"][hero]
        if counts["n"] != ref["counts"]["discordant"] or any(
            abs(totals[i] / counts["n"] - ref["agreement"][k][0]) > 1e-8
            for i, k in [(0, "joy13"), (FULL, "joy14")]
        ):
            raise ValueError("inconsistent with holdout")
        result[hero] = {
            "counts": counts,
            "from": totals[0],
            "to": totals[FULL],
            "change": changes(totals),
            "swap_alone": {k: totals[1 << i] - totals[0] for i, k in enumerate(PARTS)},
        }
    print(result)
    write(ROOT / "attribution.json", result)


if __name__ == "__main__":
    main()
