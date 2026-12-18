"""Test which matched comparisons influence the top legal decision."""

import json
import math
from functools import partial

from v9_collect import ROLES
from v915_run import run, verify
from v922_run import compare
from v931_run import NAME as ANCHOR
from v931_run import PREV as BASE
from v931_run import finish
from v931_run import matched as verify_control
from v932_focus import CONTROL as PREV
from v932_focus import OUT

NAME = "V9.32"


def matched(a, b):
    compare(
        a,
        b,
        modes=("mean_chain", "mean_chain"),
        selectors=("weighted_pairs", "weighted_pairs"),
    )
    report = json.loads((OUT / "focus.json").read_text())
    if (
        a.get("focus_top")
        or not b.get("focus_top")
        or any(
            x.get("joint_win_rank")
            or not x["weighted_rank"]
            or x["ranking_repeats"] != 8
            or x["rank_grid_sha256"] != report["rank_grid_sha256"]
            for x in (a, b)
        )
        or any(a[k] != b[k] for k in ("training", "training_A", "pairs_A"))
    ):
        raise ValueError("different objectives or samples")
    for k in ("menus", "ranked", "pairs"):
        if a["ranking"][k] != b["ranking"][k]:
            raise ValueError("changed comparison coverage")
    for role in ROLES:
        expected = report["batches"][b["batch"]][role]["trial"]["mass"]
        if any(
            not math.isclose(x["ranking"][role + "_rank_mass"], expected, rel_tol=1e-12)
            for x in (a, b)
        ):
            raise ValueError("different rank mass")
    if b["epoch"] == 1 and (
        not math.isclose(a["ppo"]["mse_J"], b["ppo"]["mse_J"], abs_tol=1e-6)
        or math.isclose(a["ranking"]["loss"], b["ranking"]["loss"], abs_tol=1e-6)
    ):
        raise ValueError(
            "expected identical initial PPO targets and a distinct ranking loss"
        )


def check_previous():
    if not (PREV / "blend.complete").is_file():
        raise ValueError("incomplete chain control")
    verify(PREV, verify_control, BASE)


if __name__ == "__main__":
    run(
        OUT,
        NAME,
        matched,
        boss_pool="mean_chain",
        previous=(PREV, ANCHOR, "mean_chain", check_previous),
        eight_repeats=True,
        weighted_rank=True,
        focus_top=True,
        eval_jobs=2,
        finalize=partial(finish, name=NAME, anchor=ANCHOR, prev=PREV, check=matched),
    )
