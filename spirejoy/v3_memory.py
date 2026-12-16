"""Non-parametric estimate of viable alternative picks, conditioned on the learned plan."""

from collections import defaultdict

import numpy as np
import torch

from v2_env import load
from v2_routes import OUT
from v2_signal import V, clean, opt
from v3_data import D
from v3_joint import plan


def used(d, j, key):
    # One long-run binary label per continuation; no credit for any particular card ID.
    plays = [
        r
        for r in d["trace"][d["path"][j]["seen"] :]
        if r[6] == "play" and r[4] and clean(r[4]) == clean(key)
    ]
    return int(
        d["outcome"] == "won"
        and len(plays) >= 2
        and any(r[8] == 3 and r[1] in ("elite", "boss") for r in plays)
    )


@torch.no_grad()
def fit_memory(net):
    rows = defaultdict(list)
    for f in sorted(OUT.glob("*-default.gz")):
        a = load(f)
        b = load(f.with_name(f.name.replace("-default", "-fork")))
        j = next(
            i
            for i, (x, y) in enumerate(zip(a["path"], b["path"], strict=False))
            if x["selected"] != y["selected"]
        )
        p = b["path"][j]
        key = V[opt(p, p["selected"])][1]
        s = b["seed"]
        more = (
            [D / f"combat/{s}-{key}.gz"]
            if b["role"] == "Ironclad"
            else [OUT / f"probe-{s}-{arm}.gz" for arm in ("build", "play", "both")]
        )
        trails = [b] + [load(path) for path in more]
        for r in trails:
            assert (
                r["path"][j]["tokens"] == p["tokens"]
                and r["path"][j]["selected"] == p["selected"]
            )
        z = net.plan(torch.from_numpy(plan(b["role"], p))).numpy()
        viable = max(used(r, j, key) for r in trails)
        win = np.mean([r["outcome"] == "won" for r in trails])
        rows[key].append(
            {
                "context": z.tolist(),
                "seed": s,
                "floor": p["floor"],
                "viable": viable,
                "win": float(win),
                "baseline": int(a["outcome"] == "won"),
            }
        )
    return dict(rows)


def propensity(rows, z, floor):
    # A prior of one success and one failure prevents certainty on small neighborhoods.
    distance = np.asarray(
        [
            np.mean((z - r["context"]) ** 2) + ((floor - r["floor"]) / 15) ** 2
            for r in rows
        ]
    )
    weight = np.exp(-2 * distance)
    mass = weight.sum()
    chance = (1 + sum(w * r["viable"] for w, r in zip(weight, rows, strict=True))) / (
        2 + mass
    )
    risk = sum(
        w * (r["baseline"] - r["win"]) for w, r in zip(weight, rows, strict=True)
    ) / (2 + mass)
    return float(chance - 0.25 * risk), float(mass)


def choose(net, memory, role, p, score):
    a = int(np.argmax(score))
    if p["type"] != 10:
        return a
    z = net.plan(torch.from_numpy(plan(role, p))).detach().numpy()
    offers = []
    for i, k in enumerate(p["kinds"]):
        if k != 17:
            continue
        key = V[opt(p, i)][1]
        if key not in memory:
            continue
        evidence, mass = propensity(memory[key], z, p["floor"])
        # One estimate per supported option. Abstain for sparse/distant neighborhoods.
        gap = max(score) - score[i]
        utility = float(evidence - 0.025 * gap)
        offers.append((i, utility, mass))
    if offers:
        p["viability"] = offers
    choices = [(u, i) for i, u, m in offers if m >= 1.5 and u >= 0.37]
    return max(choices)[1] if choices else a
