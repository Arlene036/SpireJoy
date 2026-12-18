"""Build the scorer's independent effect vocabulary. No wins, ratings or policy logits."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from axis_rollout import OPENINGS
from joyrm import RECIPES
from relay_cache import paths
from v9_collect import ROLES, digest, read

TSV = Path("../sts2-pycli/python/ppo/e2e/content_prior_v0111.tsv")
OUT = Path("joyrm/model.json")

# Resource hypotheses for observed status events. No weights for specific cards.
# Installations are checked on the current simulation lane. These are build
# hypotheses, never proof that a subsequent effect came from this status.
STATUS = {
    "MasterPlanner": "skill_reuse",
    "CorrosiveWave": "draw_payload",
    "Juggling": "attack_copy",
    "DarkEmbrace": "burn_payoff",
    "FeelNoPain": "burn_payoff",
    "Accuracy": "token_payoff",
    "Envenom": "hit_payload",
    "Juggernaut": "guard_payoff",
    "Barricade": "guard_payoff",
    "Afterimage": "play_payoff",
}


def traits(x, upgrade):
    out = set()

    def add(flag, tag):
        if flag:
            out.add(tag)

    cost = x["COST"] + upgrade * x["COST_UPG_DELTA"]
    add(x["TYPE_SKILL"], "skill")
    add(x["TYPE_ATTACK"] and (cost <= 0 or x["HITS"] > 0.21), "rapid_attack")
    add(x["HITS"] > 0.21, "multihit")
    add(x["BLOCK"] > 0, "guard")
    add(x["GAINS_STRENGTH"], "strength")
    add(x["EXHAUSTS_OTHER"], "burn")
    add(x["KW_SLY"], "on_discard")
    add(x["ENERGY"] > 0, "energy")
    add(x["DRAW"] > 0, "draw")
    add(x["X_COST"] or cost > 0.66 and x["TYPE_ATTACK"], "spender")
    add(
        cost <= 0
        and (x["TYPE_SKILL"] or x["TYPE_ATTACK"])
        and not x["KW_UNPLAYABLE"]
        and not x["X_COST"],
        "free",
    )
    return out


def profile():
    observations = defaultdict(Counter)
    for role in ROLES:
        for s in OPENINGS:
            (game,) = read(paths("binary", role, s)[0][0])
            # This sample contains repeated boss logs. Use one suffix only.
            for b in game["suffix"]:
                stack = []
                for _, (_, _, _, a) in b["events"]:
                    if a[0] == "play":
                        stack.append((a[1], a[2], set()))
                    elif a[0] == "finish":
                        uid, key, seen = stack.pop()
                        if uid != a[1]:
                            raise ValueError("overlap")
                        observations[key].update(seen | {"uses"})
                    elif stack:
                        _, _, seen = stack[-1]
                        if a[0] == "discard":
                            seen.add("discard")
                        if a[0] == "power" and a[2] > 0 and a[3] and a[1] in STATUS:
                            seen.add(STATUS[a[1]])
                        if a[0] == "gen" and a[2] == "SHIV":
                            seen.add("token")
                if stack:
                    raise ValueError("incomplete scope")
    return observations


def build():
    obs = profile()
    catalog = {}
    counts = {}
    for line in TSV.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        _, kind, name, values = line.split("\t")
        if kind != "card" or "MISSING=" in values:
            continue
        x = Counter(
            {
                k: float(v)
                for pair in values.split(",")
                if pair
                for k, v in [pair.split("=")]
            }
        )
        t = obs[name]
        verified = {
            k for k, n in t.items() if k != "uses" and n >= 2 and n >= 0.6 * t["uses"]
        }
        if verified:
            counts[name] = {k: t[k] for k in sorted(verified | {"uses"})}
        catalog[name] = [sorted(traits(x, i) | verified) for i in (0, 1)]
    return {
        "schema": "JoyRM/1",
        "lane": "v0.111.0",
        "prior": digest(TSV),
        "catalog": catalog,
        "recipes": RECIPES,
        "anchors": {k: next(iter(v)) for k, v in RECIPES.items()},
        "support": counts,
    }


if __name__ == "__main__":
    data = build()
    OUT.write_text(json.dumps(data, sort_keys=True, indent=1) + "\n")
    print(len(data["catalog"]), data["support"])
