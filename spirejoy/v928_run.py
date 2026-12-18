"""Test eight paired outcomes per ranked option with four PPO outcomes unchanged."""

import json
import math

from v9_collect import ROOT
from v915_run import run, verify
from v921_run import write
from v922_run import compare
from v923_run import validation
from v927_blend import measure
from v927_run import NAME as ANCHOR
from v927_run import OUT as PREV
from v927_run import PREV as BASE
from v927_run import matched as verify_control
from v928_eight import OUT, prepare_eight

NAME = "V9.28"


def matched(a, b):
    data = json.loads((OUT / "repeats.json").read_text())
    if (
        a["pair_selector"] != "stable_pairs"
        or b["pair_selector"] != "stable_eight"
        or a.get("ranking_repeats", 4) != 4
        or b["ranking_repeats"] != 8
        or b["rank_grid_sha256"] != data["rank_grid_sha256"]
    ):
        raise ValueError("ranking selectors or training draws changed")
    compare(
        a,
        b,
        modes=("mean_blend", "mean_blend"),
        selectors=("stable_pairs", "stable_eight"),
    )
    for key in ("training", "training_A"):
        if a[key] != b[key]:
            raise ValueError("changed PPO outcomes")
    if b["epoch"] == 1 and not math.isclose(
        a["ppo"]["mse_J"], b["ppo"]["mse_J"], abs_tol=1e-6
    ):
        raise ValueError("changed joint targets")
    for saved, label in ((a, "original"), (b, "pooled")):
        for batch, observed in (
            ("A", saved["pairs_A"]),
            (saved["batch"], saved["ranking"]["pairs"]),
        ):
            expected = sum(item[label] for item in data["batches"][batch].values())
            if observed != expected:
                raise ValueError("wrong number of ranked pairs")


def check_previous():
    if not (PREV / "blend.complete").is_file():
        raise ValueError("missing blend control")
    verify(PREV, verify_control, BASE)
    if (OUT / "V9/summary.json").is_file():
        prepare_eight()


def finish(out):
    training = json.loads((out / "repeats.json").read_text())
    if prepare_eight()[1] != training["rank_grid_sha256"]:
        raise ValueError("changed labels during training")
    verify(out, matched, PREV)
    table = json.loads((ROOT / "calibration.json").read_text())
    evaluation = validation(
        out,
        table,
        name=NAME,
        anchor=ANCHOR,
        prev=PREV,
        ref_file="blend.json",
        observe=measure,
        keys=("curve", "blend"),
    )
    write(out / "blend.json", {"training": training, "evaluation": evaluation})
    (out / "blend.complete").write_text("ok\n")


if __name__ == "__main__":
    run(
        OUT,
        NAME,
        matched,
        boss_pool="mean_blend",
        previous=(PREV, ANCHOR, "mean_blend", check_previous),
        eight_repeats=True,
        eval_jobs=2,
        finalize=finish,
    )
