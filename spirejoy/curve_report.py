"""Paired development and replay checks under frozen, untransformed scoring."""

import json
from pathlib import Path
from statistics import mean

from cover_trial import evaluator
from curve_reuse import tally
from curve_trial import PLANS, ROOT, validate
from match_report import cluster, high_turnover
from pulse_fit import EVAL
from pulse_fit import ROOT as ORIGINAL
from pulse_report import assess, strata
from pulse_reward import AXES, REFERENCE
from v8_collect import BASE
from v9_collect import PARENT, ROLES, digest
from vector_report import matched, paired
from video_rules_audit import check_manifest


def probe(role, rows, nets):
    return {
        "conditional": strata(role, rows, nets),
        "vs_linear": sum(r["linear"] != r["rules"] for r in rows),
    }


def payoffs(rows):
    if any(r["J"] and not r["win"] for r in rows):
        raise ValueError("score on a loss")
    return {
        str(k): mean(r["win"] * (0.2 + 0.8 * r["J"] ** k) for r in rows) for k in [1, 3]
    }


def results():
    ref = {
        "cover": json.loads(Path("results/cover.json").read_bytes()),
        "matched": json.loads(Path("results/match.json").read_bytes())["joint"],
    }
    binary = digest(evaluator())

    def check(path, actors):
        if check_manifest(path, "eval", EVAL) != [binary, *actors]:
            raise ValueError("evaluation mismatch")

    folders = {"instinct": ORIGINAL / "eval-instinct"}
    check(folders["instinct"], [digest(BASE)] * 2)
    out = {
        "binary": binary,
        "calibration": digest(REFERENCE),
        "training": {},
        "fixed": {},
        "roles": {},
        "contrasts": {},
    }
    for plan, (prev, _, _) in PLANS.items():
        arms = validate(plan)
        out["training"][plan] = {}
        for arm, meta in arms.items():
            folder = (
                ROOT / plan / "eval-pulse" if arm == "cubic" else prev / ("eval-" + arm)
            )
            check(folder, meta["actors"])
            folders[plan + "_" + arm] = folder
            out["training"][plan][arm] = {
                key: meta[key]
                for key in ["actors", "training", "lr", "epochs", "alpha"]
            }
        fixed = matched(
            policies={
                "parent": PARENT,
                "binary": prev / "win",
                "linear": prev / "pulse",
                "rules": ROOT / plan / "pulse",
            },
            observe=probe,
        )
        for x in fixed.values():
            x.pop("changed_picks")
        if sum(v["menus"] for v in fixed.values()) != 2054:
            raise ValueError("incomplete replay")
        out["fixed"][plan] = fixed
    raw = {name: {} for name in folders}
    for role in ROLES:
        stats = {}
        for name, folder in folders.items():
            rows, meta = assess(role, folder, EVAL)
            if name == "instinct":
                controls = [
                    r["roles"][role]["policies"]["instinct"] for r in ref.values()
                ]
            else:
                plan, arm = name.split("_")
                controls = (
                    []
                    if arm == "cubic"
                    else [ref[plan]["roles"][role]["policies"][arm]]
                )
            if any(meta != c for c in controls):
                raise ValueError("inconsistent historical control " + name)
            raw[name][role] = rows
            audit = tally(folder, role, EVAL)
            if audit["wins"] != meta["wins"]:
                raise ValueError("mismatched reuse denominator")
            meta.pop("old_score")
            meta.pop("mean_reward")
            stats[name] = dict(
                meta, payoffs=payoffs(rows), manual_reuse=audit["counts"]
            )
        out["roles"][role] = {
            "policies": stats,
            "community": ref["cover"]["roles"][role]["community"],
        }
    for plan in PLANS:
        treatment = raw[plan + "_cubic"]
        for label in ("instinct", plan + "_win", plan + "_pulse"):
            control = raw[label]
            out["contrasts"][plan + "_cubic_minus_" + label] = {
                "pooled": cluster(control, treatment),
                **{
                    role: {
                        **paired(control[role], treatment[role], dimensions=AXES),
                        **high_turnover(control[role], treatment[role]),
                    }
                    for role in ROLES
                },
            }
    return out


if __name__ == "__main__":
    print(json.dumps(results(), indent=2, allow_nan=False))
