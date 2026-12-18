"""Matched joint PPO test of a bounded, productive redraw reward."""

import json
import math

from v9_collect import ROLES
from v915_run import run, verify
from v922_run import compare
from v928_eight import prepare_eight
from v931_run import evaluate_scores
from v933_run import NAME as ANCHOR
from v933_run import OUT as PREV
from v933_run import PREV as BASE
from v933_run import matched as verify_control
from v934_profile import preflight
from v934_reuse import OUT, measure

NAME = "V9.34"


def matched(a, b):
    compare(
        a,
        b,
        modes=("mean_chain", "mean_reuse"),
        selectors=("weighted_pairs", "weighted_pairs"),
    )
    report = json.loads((OUT / "weights.json").read_text())
    if (
        any(
            not x.get("center_kinds")
            or not x.get("focus_top")
            or not x.get("weighted_rank")
            or x.get("joint_win_rank")
            or x["ranking_repeats"] != 8
            for x in (a, b)
        )
        or a["rank_grid_sha256"] != report["control_sha256"]
        or b["rank_grid_sha256"] != report["rank_grid_sha256"]
    ):
        raise ValueError("different labels or ranking treatment")
    stats = report["batches"][b["batch"]]
    if b["ranking"]["pairs"] != sum(x["weighted_pairs"] for x in stats.values()) or b[
        "pairs_A"
    ] != sum(x["weighted_pairs"] for x in report["batches"]["A"].values()):
        raise ValueError("different ranking coverage")
    for role in ROLES:
        if b["ranking"][role + "_centered"] != stats[role][
            "weighted_menus"
        ] or not math.isclose(
            b["ranking"][role + "_rank_mass"], stats[role]["mass"], abs_tol=1e-10
        ):
            raise ValueError("changed coverage or weights")
    if b["epoch"] == 1 and math.isclose(
        a["ppo"]["mse_J"], b["ppo"]["mse_J"], abs_tol=1e-10
    ):
        raise ValueError("unchanged initial joint targets")


def check_previous():
    if (
        not (PREV / "diagnostics.complete").is_file()
        or not (OUT / "profile.json").is_file()
    ):
        raise ValueError("missing control or training profile")
    verify(PREV, verify_control, BASE)


def finish(out):
    verify(out, matched, PREV)
    training = preflight(*prepare_eight(output=out, boss_pool="mean_reuse"))
    stats = json.loads((out / "profile.json").read_text())
    first = [
        json.loads((out / name / "summary.json").read_text())
        for name in ("epoch1", "epoch2")
    ]
    for role in ROLES:
        actual = sum(x["training"][role + "_J"] for x in first)
        if not math.isclose(
            actual, stats[role]["parents"]["score_reuse_sum"], abs_tol=1e-9
        ):
            raise ValueError("parent PPO targets disagree")
    evaluate_scores(out, NAME, ANCHOR, PREV, training, extra=("reuse", measure))


if __name__ == "__main__":
    run(
        OUT,
        NAME,
        matched,
        boss_pool="mean_reuse",
        previous=(PREV, ANCHOR, "mean_chain", check_previous),
        eight_repeats=True,
        weighted_rank=True,
        focus_top=True,
        center_kinds=True,
        eval_jobs=2,
        finalize=finish,
    )
