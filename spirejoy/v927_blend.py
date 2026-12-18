"""Use secondary evidence when one of three normalized dimensions dominates."""

import math
from collections import Counter

from v9_score import DIMS, raw, score
from v923_effect import evidence
from v924_curve import smooth


def blend(values):
    """Three quarters of the maximum and one quarter of the arithmetic mean."""
    if len(values) != 3 or not all(0 <= v <= 1 for v in values):
        raise ValueError("expected three bounded dimensions")
    return 0.75 * max(values) + math.fsum(values) / 12


def measure(game, table, role, counts=None):
    counts = Counter() if counts is None else counts
    counts["runs"] += 1
    if not game["won"]:
        return 0.0, 0.0
    if len(game["bosses"]) != 2:
        raise ValueError("both boss scores required")
    control, trial = 0.0, 0.0
    for boss in game["bosses"].values():
        trace = raw(boss, k=None, detail=True)
        dims = score([trace], table, role)["best"]
        facts = evidence(boss, trace)
        peak = facts["peak"]
        values = [dims[k] for k in DIMS]
        high = max(values)
        mixed = blend(values)
        old, new = smooth(high, peak), smooth(mixed, peak)
        counts.update(
            encounters=1,
            zero_base=int(high == 0),
            with_evidence=int(peak > 0),
            only_one_positive=int(sum(v > 0 for v in values) == 1),
            lower_positive=int(any(0 < v < high for v in values)),
            saturated_max=int(high == 1),
            saturated_blend=int(mixed == 1),
            blocked_bonus=int(high == 1 and peak > 0),
            recovered_bonus=int(high == 1 and peak > 0 and new > mixed),
            mean_curve_bonus_sum=old - high,
            mean_blend_bonus_sum=new - mixed,
        )
        counts.update(facts["observed"])
        for k, v in dims.items():
            counts[k + "_sum"] += v
            counts[k + "_below_max"] += int(0 < v < high)
        control += old / 2
        trial += new / 2
    counts.update(
        wins=1,
        score_curve_sum=control,
        score_blend_sum=trial,
        changed_wins=int(abs(control - trial) > 1e-10),
    )
    return control, trial
