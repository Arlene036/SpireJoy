"""Match V9.34 and stop gradients through the ranking scale only."""

import json
import math
from pathlib import Path

from v9_collect import ROLES
from v915_run import run, verify
from v922_run import compare
from v931_run import evaluate_scores
from v934_reuse import measure
from v934_run import NAME as ANCHOR
from v934_run import OUT as PREV
from v934_run import PREV as BASE
from v934_run import matched as verify_control

NAME = "V9.35"
OUT = Path("runs/v935")


def matched(a, b):
    compare(
        a,
        b,
        modes=("mean_reuse", "mean_reuse"),
        selectors=("weighted_pairs", "weighted_pairs"),
    )
    if a.get("detach_spread") or not b.get("detach_spread"):
        raise ValueError("wrong ranking treatment")
    report = json.loads((OUT / "focus.json").read_text())
    if report != json.loads((PREV / "focus.json").read_text()) or any(
        not x["focus_top"]
        or not x.get("center_kinds")
        or x["ranking_repeats"] != 8
        or not x["weighted_rank"]
        or x.get("joint_win_rank")
        or x["rank_grid_sha256"] != report["rank_grid_sha256"]
        for x in (a, b)
    ):
        raise ValueError("changed targets or weights")
    if any(a[k] != b[k] for k in ("training", "training_A", "pairs_A")):
        raise ValueError("different PPO observations or targets")
    for k in ("menus", "ranked", "pairs", *(r + "_rank_mass" for r in ROLES)):
        if a["ranking"][k] != b["ranking"][k]:
            raise ValueError("different comparison set or weights")
    for role in ROLES:
        n = report["batches"][b["batch"]][role]["trial"]["menus"]
        if not 1 < b["ranking"][role + "_centered"] <= n:
            raise ValueError("missing matched contexts")
    if b["epoch"] == 1 and (
        not math.isclose(a["ppo"]["mse_J"], b["ppo"]["mse_J"], abs_tol=1e-6)
        or not math.isclose(a["ranking"]["loss"], b["ranking"]["loss"], abs_tol=1e-4)
    ):
        raise ValueError("different initial values or ranking objective at source")


def check_previous():
    if not (PREV / "diagnostics.complete").is_file():
        raise ValueError("incomplete control")
    verify(PREV, verify_control, BASE)


def finish(out):
    verify(out, matched, PREV)
    training = json.loads((PREV / "weights.json").read_text())
    evaluate_scores(out, NAME, ANCHOR, PREV, training, extra=("reuse", measure))


if __name__ == "__main__":
    run(
        OUT,
        NAME,
        matched,
        boss_pool="mean_reuse",
        previous=(PREV, ANCHOR, "mean_reuse", check_previous),
        eight_repeats=True,
        weighted_rank=True,
        focus_top=True,
        center_kinds=True,
        detach_spread=True,
        eval_jobs=2,
        finalize=finish,
    )
