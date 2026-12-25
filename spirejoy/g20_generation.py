"""Predeclared follow-up to the Graph 19 disagreement. No names, no policy input.

Can both scorers recognize recurring output from different generated instances?
Evaluate on fresh Graph 20 openings, with losses in the denominator.
"""

import json
from pathlib import Path

import numpy as np

from g11_eval import wait_for
from g19_run import read
from g20_analysis import generation
from g20_eval import check
from g20_run import FOLDER, MAIN, ROLES, TEST, write
from joyrm.joy17 import Joy17RewardModel
from kg_report import mesh_observe, strip, thin
from pulse_reward import Pulse


def profile(boss):
    log = generation(boss)
    n = max(t for _, (t, *_) in boss["events"])
    if n < 1:
        raise ValueError("empty fight")
    return {
        k: (float(amount / log["total"]), len(log["turns"][k]) / n, len(log["ids"][k]))
        for k, amount in log["hits"].items()
    }


def sustained(a, b):
    """One anonymous output type must clear each criterion in each encounter."""
    eligible = {k for k in a.keys() & b.keys() if min(a[k][2], b[k][2]) >= 2}
    mass = max((min(a[k][0], b[k][0]) for k in eligible), default=0.0)
    rate = max((min(*a[k][:2], *b[k][:2]) for k in eligible), default=0.0)
    return mass, rate


def counts(rows):
    win, joy, pulse, mass, rate = np.asarray(rows).T
    strong = rate >= 0.5
    if (strong & (win == 0)).any() or (rate > mass).any():
        raise ValueError("bad support")
    return {
        "runs": len(win),
        "wins": int(win.sum()),
        "sustained": int(strong.sum()),
        "majority": int(sum(mass >= 0.5)),
        "continuous_over_starts": float(rate.mean()),
        "both": int(sum(strong & (joy == 1) & (pulse == 1))),
        "joy_only": int(sum(strong & (joy == 1) & (pulse == 0))),
        "pulse_only": int(sum(strong & (joy == 0) & (pulse == 1))),
        "neither": int(sum(strong & (joy == 0) & (pulse == 0))),
        "joy": int(joy.sum()),
        "pulse": int(pulse.sum()),
    }


def contrast(a, b):
    # Aligned starts in each of two opening blocks, all failures contribute zero.
    x, y = np.asarray(a)[:, -1], np.asarray(b)[:, -1]
    z = np.stack(((x >= 0.5).astype(float) - (y >= 0.5), x - y), axis=1)
    rng = np.random.default_rng(2053)
    m = len(x) // 2
    boot = sum(z[rng.integers(i, i + m, (2500, m))].mean(1) / 2 for i in (0, m))
    return np.vstack([z.mean(0), np.quantile(boot, [0.025, 0.975], axis=0)]).T.tolist()


def main():
    judge = Joy17RewardModel()
    cuts = json.loads(Path("results/graph20-audit.json").read_text())
    out = {"locks": check(), "roles": {}}
    for h in ROLES:
        p = Pulse(h)
        data = {}
        if cuts[h]["pulse_cut"] != p.reference["cut"]:
            raise ValueError("cutoff drift")
        for k in ("win", "standard", "guide"):
            rows = data[k] = []
            for s in TEST:
                path = FOLDER / k / f"{h}-{s}.gz"
                wait_for(path)
                (g,) = read(path)
                if not g["won"]:
                    rows.append([0] * 5)
                    continue
                g.pop("kg")
                a, b = map(profile, g["bosses"].values())
                pulse = p.target(thin(mesh_observe.strip(strip(g))))
                joy = judge.evaluate(g)["rule17"]["joy"]
                rows.append(
                    [
                        1,
                        joy >= cuts[h]["matched_joy_cut"],
                        pulse >= p.reference["cut"],
                        *sustained(a, b),
                    ]
                )
            print(h, k, counts(rows), flush=True)
        out["roles"][h] = {
            "counts": {k: counts(data[k]) for k in MAIN},
            "paired": [
                {"guide_minus": k, "diff": contrast(data["guide"], data[k])}
                for k in ("standard", "win")
            ],
        }
    write(Path("results/graph20-generation.json"), out)


if __name__ == "__main__":
    main()
