"""Act-matched fork coverage plus a bounded policy-head update."""

import argparse
import json
from pathlib import Path

from cover_trial import evaluator
from pulse_fit import ARMS, STARTS, evaluate, train
from pulse_schedule import planned_roots, verify
from v9_collect import PARENT, collect, digest, train_starts, weights
from video_rules_audit import check_manifest

ROOT = Path("runs/actmatch")
SCHEDULE = ROOT / "scheduled"
CONFIRM = ROOT / "confirm"
RANK = ROOT / "rank"


def check():
    verify(dest=SCHEDULE, match_act=True)


def validate_arm(arm, root=ROOT):
    summary = json.loads((root / arm / "summary.json").read_text())
    meta = summary["training"]
    if (
        summary["smoke"]
        or summary["arm"] != arm
        or summary["alpha"] != ARMS[arm]
        or summary["actors"] != [digest(p) for p in weights(root / arm)]
        or meta["roots_sha256"] != digest(SCHEDULE / "roots.json")
        or meta["new"] != check_manifest(SCHEDULE, "sweep", STARTS)
        or len(summary["epochs"]) != 3
    ):
        raise ValueError("wrong matched checkpoint")
    return summary


def run(what, jobs):
    if what == "collect":
        collect(
            SCHEDULE,
            weights(PARENT),
            STARTS,
            "sweep",
            jobs,
            roots=planned_roots(match_act=True),
        )
        check()
    elif what == "confirm":
        collect(CONFIRM, weights(PARENT), train_starts(0, 0), "confirm", jobs)
    elif what == "fit":
        check()
        train(sweep=SCHEDULE, root=ROOT, version="pulse-matched")
    elif what == "report":
        from match_report import results

        print(json.dumps(results(), indent=2, allow_nan=False))
    elif what.startswith("tune-"):
        from match_rank import tune

        arm = what.split("-")[1]
        check()
        tune(arm, validate_arm(arm))
    else:
        root = RANK if what.startswith("rank-") else ROOT
        arm = what.removeprefix("rank-")
        validate_arm(arm, root)
        evaluate(arm, jobs, root=root, actor=evaluator())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "mode",
        choices=[
            "collect",
            "confirm",
            "fit",
            "report",
            *ARMS,
            *("tune-" + k for k in ARMS),
            *("rank-" + k for k in ARMS),
        ],
    )
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    run(args.mode, args.jobs)
