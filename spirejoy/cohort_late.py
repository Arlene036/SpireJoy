"""Shadow audit only. Can early, retained strength support a much later payoff?"""

from collections import Counter, defaultdict
from math import sqrt

import numpy as np

import tandem_alignment
import wake_rewards
from cohort_rewards import ROOT, load
from joyrm.cohort import CohortRewardModel
from joyrm.ember import components
from joyrm.rise import STRENGTH_CAP
from joyrm.wake import thin
from junction_data import write
from pulse_reward import Pulse
from rise_signal import contrast
from v9_collect import ROLES


def coverage(flow, events, total, horizon):
    """Only deposits earned by turn six count. Repeated packets have no count bonus."""
    early = {
        str(x["index"]): x["key"]
        for x in flow["grants"]
        if x["kept"] and events[x["index"]][1][0] <= 6
    }
    shares = Counter()
    turns = defaultdict(set)
    seen = set()
    for hit in flow["hits"]:
        t = events[hit["play"]][1][0]
        if t > horizon or hit["damage"] <= 0:
            continue
        if hit["hit"] in seen:
            raise ValueError("duplicate hit")
        seen.add(hit["hit"])
        amounts = Counter()
        for i, n in hit["sources"].items():
            if i in early:
                amounts[early[i]] += n
        for k, n in amounts.items():
            x = min(n, hit["amount"])
            if x > 0:
                shares[k] += hit["damage"] / total * x / (STRENGTH_CAP + x)
                turns[k].add(t)
    return {k: sqrt(v) for k, v in shares.items() if len(turns[k]) >= 2}


def trial(g, r, horizon):
    if not g["won"]:
        return 0.0, 0.0
    left, right = [
        coverage(flow, b["events"], f["effective_damage"], horizon)
        for flow, b, f in zip(
            r["growth_flow"], g["bosses"].values(), r["fights"], strict=True
        )
    ]
    shared = max(
        (min(left[k], right[k]) for k in left.keys() & right.keys()), default=0.0
    )
    # A separate route replaces growth, so the same evidence cannot pay twice.
    alternative = components(
        shared, r["combat"], r["conversion"], 0.0, r["recurrence"], r["off_axis"]
    )[0]
    j = max(alternative, r["joy"])
    return shared, 0.1 + 0.9 * j * j


def main():
    import json

    judge = CohortRewardModel()
    target = load()
    inputs = json.loads((ROOT / "growth.json").read_text())
    receipt = judge.evaluate(inputs)
    example = {
        "paid": receipt["reward"],
        "six": trial(inputs, receipt, 6),
        "all": trial(inputs, receipt, float("inf")),
    }
    stats = {h: Counter() for h in ROLES}
    groups = defaultdict(list)
    for split, k, i, _, g in wake_rewards.inputs():
        r = judge.evaluate(g)
        if target[split][k][i] != r["reward"]:
            raise ValueError("different policy payments")
        c = stats[k.split("-")[0]]
        _, six = trial(g, r, 6)
        shared, late = trial(g, r, float("inf"))
        if g["won"]:
            c.update(
                wins=1,
                any_shared=int(shared > 0),
                missing=int(shared > 0 and not r["realized"]),
                better=int(late > r["reward"] + 1e-8),
                past_six=int(late > six + 1e-8),
            )
        if split != "natural":
            groups[split, k].append([r["reward"], six, late])
    impact = {h: Counter() for h in ROLES}
    for (_, k), a in groups.items():
        before, six, after = np.asarray(a).reshape(-1, 4, 3).transpose(2, 0, 1)
        c = impact[k.split("-")[0]]
        c.update(contrast(before, after))
        c["flips_due_to_window"] += contrast(six, after)["label_flips"]
    print(example, stats, impact, flush=True)
    held = defaultdict(list)
    pulses = {h: Pulse(h) for h in ROLES}
    for k, g in wake_rewards.held():
        p = pulses[k[0].split("-")[0]]
        r = judge.evaluate(g)
        held[k].append(
            {
                "win": g["won"],
                "high": g["won"] and p.target(thin(g)) >= p.reference["cut"],
                "paid": r["reward"],
                "six": trial(g, r, 6)[1],
                "late": trial(g, r, float("inf"))[1],
            }
        )
    result = tandem_alignment.describe(held, ("paid", "six", "late"), "late")
    if (
        len(groups) != 160
        or len(held) != 160
        or sum(len(a) for a in held.values()) != 784
    ):
        raise ValueError("incomplete ablation")
    print(result, flush=True)
    write(
        ROOT / "late.json",
        {"example": example, "training": stats, "labels": impact, "held": result},
    )


if __name__ == "__main__":
    main()
