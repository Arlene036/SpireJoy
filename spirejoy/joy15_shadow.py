"""Offline counterfactual feasibility checks. Never feed these pilot labels to PPO."""

from math import isfinite
from statistics import mean

from joy15_evidence import scores
from joyrm.realized import timeline
from v9_score import raw


def paid_path(b, pair):
    """Does a same-turn path through both instances terminate in useful output?"""
    seq, plays = timeline(b)
    g = raw(b, k=max(t for _, (t, *_) in seq), detail=True)
    paths = {}
    for i, p in plays.items():
        bit = 1 if p.uid == pair[0] else 2 if p.uid == pair[1] else 0
        paths[i] = {bit}
        for q in g["parents"][i]:
            if q in paths and plays[q].turn == p.turn and plays[q].uid != p.uid:
                paths[i].update(bits | bit for bits in paths[q])
    for j, i, amount in g["ledger"]:
        turn, _, _, a = seq[j][1]
        if (
            turn <= 6
            and i in paths
            and 3 in paths[i]
            and amount > 0
            and plays[i].turn == turn
            and (a[0] == "incoming" or a[0] == "hit" and a[5][0] == "self")
        ):
            return True
    return False


def eligible(record):
    """One screening rule only. No winner threshold or singleton dependence bonus.

    A card/relic chain needs its own observed path before eligibility. The
    observer has no slot-specific resource lineage. Leave it unmeasured.
    """
    if record["j"] != 2 or not record["paid"] or record["exposure6"] != record["n"]:
        return None
    if (
        record["n"] != 6
        or len(record["d"]) != 2
        or any(len(v) != 6 for v in record["d"])
    ):
        return None
    # Conservative sensitivity readout. Check both treatment definitions
    # in the first three streams and in the three additional streams.
    vectors = [v for mode in record["d"] for v in mode]
    if any(v[2] <= 0 for v in vectors):
        return None
    # Use the second block only for estimating scale. Keep signed data
    # separately. The fixed 1000 bound must hold for each raw arm.
    if record["max_d6"] > 1000:
        return None
    return min(mean(v[2] for v in mode[3:]) for mode in record["d"]) / 2000


def shadow(batch, confidence):
    """Use the same mix for every menu. Missing coverage disables it globally."""
    if not batch or not isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("invalid batch or confidence")
    for _q, _event, synergies in batch:
        if len(synergies) != 2 or any(
            s is not None and not 0 <= s <= 1 for s in synergies
        ):
            raise ValueError("one pair per boss required")
    complete = all(s is not None for _, _, vals in batch for s in vals)
    c = confidence if complete else 0
    result = []
    for q, event, synergies in batch:
        s = (1 - c) * event + c * mean(synergies) if c else event
        j = scores(q, s)["event"]
        result.append({"J": j, "R": 0.10 + 0.90 * j * j, "c": c})
    return result


def resource_control(rows, original, targets, catalog):
    """Disambiguate nested energy gain from direct evidence of a resource source."""
    _, plays = timeline(original)
    trigger = next(
        p
        for p in plays.values()
        if p.auto and p.uid == targets[0] and p.source is not None and p.seen("gain")
    )
    if plays[trigger.source].uid != targets[1]:
        raise ValueError("source mismatch")
    by_mask = {r["arm"]: r["battle"] for r in rows if r["stream"] == 0}
    gains = []
    for mask in (0, 1, 2, 3):
        gains.append(
            sum(
                a[1]
                for _, (turn, _, _, a) in by_mask[mask]["events"]
                if turn == trigger.turn and a[0] == "gain"
            )
        )
    return {
        "native_energy": any(
            {"energy", "on_discard"} <= set(level) for level in catalog[trigger.key]
        ),
        "turn": trigger.turn,
        "turn_energy_by_mask": gains,
        "disabled_body_still_has_gain": gains[1] >= gains[0],
    }
