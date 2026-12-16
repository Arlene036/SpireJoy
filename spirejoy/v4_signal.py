"""Mechanism observations only. No card names, choice labels or deck-size bonuses."""

from itertools import groupby

import numpy as np

from v2_signal import stats

# Predictions are probabilities of observing these events in a future fight.
TARGETS = ("draw", "energy", "menu", "offered", "taken", "linked", "exhaust", "flash")


def fights(d):
    """One row per fight. Events in row i resolve the previous action, not action i."""
    if len(d["events"]) != len(d["trace"]):
        raise ValueError("Misaligned observations")
    out = []
    for _, group in groupby(enumerate(d["trace"]), lambda t: t[1][0]):
        rows = list(group)
        start, first = rows[0]
        observed = set()
        effort = 0
        offers = picks = linked = menus = 0
        for _, turn in groupby(rows, lambda t: t[1][2]):
            turn = list(turn)
            if turn[0][1][2] > 6:
                continue
            payoff = False
            fresh = False
            redeployed = False
            prev = None
            for i, r in turn:
                e = d["events"][i]
                # Legal selections refer to the current menu.
                for k in ("menu", "offered", "taken"):
                    if e[k]:
                        observed.add(k)
                menus += int(e["menu"])
                offers += int(e["offered"])
                picks += int(e["taken"])
                if prev is not None:
                    for k in ("draw", "linked", "exhaust", "flash"):
                        if e[k]:
                            observed.add(k)
                    gain = e["energy"] > prev["energy"]
                    if gain:
                        observed.add("energy")
                    fresh |= bool(e["draw"] or gain)
                    # An observed automatic play of the same discarded card, or
                    # an effect draw/net energy gain followed by another play.
                    linked += e["linked"]
                    payoff |= bool(e["linked"])
                    redeployed |= fresh and r[6] == "play"
                prev = e
            # Only credit a chain on a turn that actually reduced enemy HP.
            # Do not assume that the missing terminal hit dealt lethal damage.
            damage = max(0, turn[0][1][3] - turn[-1][1][3])
            effort = max(
                effort, min(damage / 50, 1) * max(float(payoff), 0.75 * redeployed)
            )
        out.append(
            (
                start,
                first[8],
                first[1],
                [float(k in observed) for k in TARGETS],
                effort,
                menus,
                offers,
                picks,
                linked,
            )
        )
    return out


def summarize(d):
    rows = fights(d)
    s = stats(d)
    elite = [r[4] for r in rows if r[1] >= 2 and r[2] in ("elite", "boss")]
    chain = sum(elite) / max(1, len(elite))
    q = 0.75 * s["proxy"] + 0.25 * chain
    return dict(
        s,
        chain=chain,
        quality=q,
        value=s["win"] * (0.16 + 0.84 * q**3),
        **{
            k: sum(r[i] for r in rows)
            for i, k in enumerate(("menus", "eligible", "taken", "linked"), 5)
        },
    )


def later(rows, seen):
    remaining = [r[3] for r in rows if r[0] >= seen][:3]
    if not remaining:
        return None
    return np.mean(remaining, axis=0, dtype=np.float32)
