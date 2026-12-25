"""Predeclared follow-up to the Graph 19 disagreement. No names, no policy input.

Can both scorers recognize recurring output from different generated instances?
Evaluate on fresh Graph 21 openings, with losses in the denominator.
"""

import json
from pathlib import Path

from g11_eval import wait_for
from g19_run import read
from g20_generation import contrast, counts, profile, sustained
from g21_collect import write
from g21_eval import check
from g21_run import FOLDER, MAIN, ROLES, TEST
from joyrm.joy17 import Joy17RewardModel
from kg_report import mesh_observe, strip, thin
from pulse_reward import Pulse


def main():
    judge = Joy17RewardModel()
    cuts = json.loads(Path("results/graph20-audit.json").read_text())
    out = {"locks": check(), "roles": {}}
    for h in ROLES:
        p = Pulse(h)
        data = {}
        if cuts[h]["pulse_cut"] != p.reference["cut"]:
            raise ValueError("cutoff drift")
        for k in MAIN:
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
                for k in MAIN
                if k != "guide"
            ],
        }
    write(Path("results/graph21-generation.json"), out)


if __name__ == "__main__":
    main()
