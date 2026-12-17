"""One new autonomous panel for the frozen policies. Score only a complete panel."""

import argparse
import json

from cover_trial import evaluator
from curve_reuse import tally
from curve_trial import PLANS, ROOT, validate
from match_report import cluster, high_turnover
from pulse_fit import EVAL, STARTS
from pulse_report import assess
from pulse_reward import REFERENCE
from replica_probe import BLOCKS
from v8_collect import BASE
from v9_collect import CAL, PANEL, ROLES, TEST, collect, digest, train_starts, weights
from video_rules_audit import check_manifest

OUT = ROOT / "fresh"
FRESH = range(96820000, 96820048)


def actors(plan):
    base = PLANS[plan][0]
    return {
        "instinct": [BASE, BASE],
        "win": weights(base / "win"),
        "pulse": weights(base / "pulse"),
        "cubic": weights(ROOT / plan / "pulse"),
    }


def folder(plan, arm):
    return OUT / arm if plan == "cover" or arm == "instinct" else OUT / plan / arm


def design(plan="cover"):
    paths = actors(plan)
    if set(FRESH).intersection(
        set().union(CAL, PANEL, TEST, train_starts(0, 0), EVAL, STARTS, *BLOCKS)
    ):
        raise ValueError("overlapping panel")
    docs = validate(plan)
    for arm in docs:
        if docs[arm]["actors"] != [digest(f) for f in paths[arm]]:
            raise ValueError("inconsistent checkpoint")
    return {
        "start": FRESH.start,
        "end_inclusive": FRESH.stop - 1,
        "calibration": digest(REFERENCE),
        "binary": digest(evaluator()),
        "actors": {k: [digest(f) for f in v] for k, v in paths.items()},
    }


def run(jobs, plan):
    paths = actors(plan)
    OUT.mkdir(exist_ok=True, parents=True)
    path = folder(plan, "panel.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    manifest = design(plan)
    if not path.exists():
        with path.open("x") as f:
            json.dump(manifest, f, indent=2)
    if json.loads(path.read_bytes()) != manifest:
        raise ValueError("panel changed")
    for arm, files in paths.items():
        if plan == "matched" and arm == "instinct":
            continue
        collect(folder(plan, arm), files, FRESH, "eval", jobs, actor=evaluator())


def report(plan):
    d = design(plan)
    if json.loads(folder(plan, "panel.json").read_bytes()) != d:
        raise ValueError("panel changed")
    for arm, actors in d["actors"].items():
        path = folder(plan, arm)
        if check_manifest(path, "eval", FRESH) != [d["binary"], *actors] or len(
            list(path.glob("*.gz"))
        ) != len(FRESH) * len(ROLES):
            raise ValueError("incomplete or changed panel")
    rows = {k: {} for k in d["actors"]}
    d["roles"] = {}
    for role in ROLES:
        item = {}
        for arm in d["actors"]:
            rows[arm][role], meta = assess(role, folder(plan, arm), FRESH)
            meta.pop("mean_reward")
            meta.pop("old_score")
            item[arm] = dict(
                meta, manual_reuse=tally(folder(plan, arm), role, FRESH)["counts"]
            )
        d["roles"][role] = item
    d["differences"] = {
        k: {
            "pooled": cluster(rows[k], rows["cubic"]),
            **{r: high_turnover(rows[k][r], rows["cubic"][r]) for r in ROLES},
        }
        for k in d["actors"]
        if k != "cubic"
    }
    return d


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["run", "report"])
    cli.add_argument("--plan", choices=tuple(PLANS), default="cover")
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    if args.stage == "run":
        run(args.jobs, args.plan)
    else:
        print(json.dumps(report(args.plan), indent=2, allow_nan=False))
