"""Cross-check terminal scores against observed sequences, independently of training."""

import json
from collections import Counter
from pathlib import Path

from curve_fresh import FRESH, folder
from curve_reuse import audit_fight
from curve_trial import PLANS, ROOT
from match_flow import observe
from pulse_fit import EVAL
from pulse_fit import ROOT as ORIGINAL
from pulse_report import play_checks
from pulse_reward import Pulse, measure, norm_styles, raw_styles
from v9_collect import ROLES
from vector_report import games


def sequences(g, role):
    fights = list(g["bosses"].values())
    repeated = [audit_fight(b)["same_turn"] > 0 for b in fights]
    refill = [observe(b)["converted"] > 0 for b in fights]
    discard = bool(play_checks(g, role)["repeat_discard_auto"])
    return {
        "direct_repeat": any(repeated),
        "refill_convert": any(refill),
        "repeated_discard": discard,
        "repeat_without_refill": any(
            a and not b for a, b in zip(repeated, refill, strict=True)
        ),
        "any_sequence": any(repeated) or any(refill) or discard,
    }


def crosscheck(source, role, starts, expected):
    rule = Pulse(role)
    out = {"high": Counter(), "other": Counter()}
    for g in games(source, role, starts):
        if not g["won"]:
            continue
        x = measure(g)
        scores = norm_styles(raw_styles(x), rule.reference["knots"])
        route = ("burst", "cycle", "combo")[scores.index(max(scores))]
        bucket = out["high" if rule.score(x) >= rule.reference["cut"] else "other"]
        bucket[route] += 1
        bucket["wins"] += 1
        bucket.update({k: int(v) for k, v in sequences(g, role).items()})
    if (
        out["high"]["wins"] != expected["proxy_high"]
        or sum(t["wins"] for t in out.values()) != expected["wins"]
        or sum(t["direct_repeat"] for t in out.values())
        != expected["manual_reuse"]["same_turn"]
    ):
        raise ValueError("inconsistent panel or scoring")
    return out


def audit():
    result = {}
    dev = json.loads(Path("results/curve.json").read_bytes())["roles"]
    for plan, (base, _, _) in PLANS.items():
        fname = "curve_fresh" if plan == "cover" else "curve_supp"
        fresh = json.loads(Path("results", fname + ".json").read_bytes())["roles"]
        for role in ROLES:
            for arm in ("instinct", "win", "pulse", "cubic"):
                if arm == "instinct" and plan != "cover":
                    continue
                label = "instinct" if arm == "instinct" else f"{plan}_{arm}"
                old = {
                    "instinct": ORIGINAL / "eval-instinct",
                    "cubic": ROOT / plan / "eval-pulse",
                }.get(arm, base / f"eval-{arm}")
                result.setdefault(role, {})[label] = {
                    "dev": crosscheck(old, role, EVAL, dev[role]["policies"][label]),
                    "fresh": crosscheck(
                        folder(plan, arm), role, FRESH, fresh[role][arm]
                    ),
                }
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
