"""Post-fit diagnostic only. Do the same partners deliver a delayed result in both bosses?"""

import json
from collections import Counter, defaultdict
from itertools import combinations
from math import sqrt

from joyrm.wake import WakeRewardModel, components, thin
from junction_data import write
from pulse_reward import Pulse
from tandem_alignment import describe
from v9_collect import ROLES
from wake_rewards import ROOT, held


def routes(r):
    """No stacking pairs. Require shared status type and same two distinct permanent identities."""
    fights = []
    for f, t in zip(r["fights"], r["delayed"], strict=True):
        evidence = defaultdict(Counter)
        for row in t["packets"]:
            for a, b in combinations(sorted(row["sources"]), 2):
                evidence[row["kind"], a, b][row["turn"]] += row["supported"]
        fights.append(
            {
                key: sum(d.values()) / f["effective_damage"]
                for key, d in evidence.items()
            }
        )
    return max(
        (
            sqrt(fights[0][k] * fights[1][k])
            for k in fights[0].keys() & fights[1].keys()
        ),
        default=0.0,
    )


def counterfactual(r):
    """A hypothetical alternative to P only, weighted by the linked share in each fight."""
    proof = routes(r)
    p = max(r["realized"], proof)
    j = components(
        p, r["combat"], r["conversion"], r["scaling"], r["recurrence"], r["off_axis"]
    )[0]
    return proof, j


def review():
    m = WakeRewardModel()
    counts = defaultdict(Counter)
    rows = defaultdict(list)
    pulse = {k: Pulse(k) for k in ROLES}
    for k, g in held():
        role = k[0].split("-")[0]
        if not g["won"]:
            rows[k].append({"win": False})
            continue
        r = m.evaluate(g)
        proof, j = counterfactual(r)
        if not r["joy"] <= j + 1e-10 <= 1.000000001:
            raise ValueError("invalid score")
        c = counts[role]
        c.update(
            wins=1,
            paid=any(d["linked"] for d in r["delayed"]),
            both=all(d["linked"] for d in r["delayed"]),
            same_pair=proof > 0,
            missed=proof > 0 and r["realized"] == 0,
            raised=proof > r["realized"],
        )
        q = pulse[role]
        rows[k].append(
            {
                "win": True,
                "high": q.target(thin(g)) >= q.reference["cut"],
                "wake": r["joy"],
                "route": j,
            }
        )
    out = {"counts": counts, "comparison": describe(rows, ("wake", "route"), "route")}
    sample = json.loads((ROOT / "delayed-receipt.json").read_text())
    out["sample"] = counterfactual(sample)
    write(ROOT / "routes.json", out)
    print(out)


if __name__ == "__main__":
    review()
