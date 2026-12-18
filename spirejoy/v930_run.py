"""Compare ranking on shared wins with ranking on all paired outcomes."""

import json
import math

from v9_collect import ROOT
from v915_run import run, verify
from v921_run import write
from v922_run import compare
from v923_run import validation
from v927_blend import measure
from v928_eight import prepare_eight
from v929_run import NAME as ANCHOR
from v929_run import OUT as PREV
from v929_run import PREV as BASE
from v929_run import matched as verify_control
from v930_joint import OUT, preflight

NAME = "V9.30"


def matched(a, b):
    data = json.loads((OUT / "joint-wins.json").read_text())
    if (
        a.get("joint_win_rank")
        or not b["joint_win_rank"]
        or not all(x["weighted_rank"] for x in (a, b))
        or any(
            x.get("ranking_repeats") != 8
            or x["rank_grid_sha256"] != data["rank_grid_sha256"]
            for x in (a, b)
        )
    ):
        raise ValueError("expected identical eight-draw panels")
    compare(
        a,
        b,
        modes=("mean_blend", "mean_blend"),
        selectors=("weighted_pairs", "joint_win_pairs"),
    )
    if any(a[k] != b[k] for k in ("training", "training_A")):
        raise ValueError("changed PPO outcomes")
    if b["epoch"] == 1 and not math.isclose(
        a["ppo"]["mse_J"], b["ppo"]["mse_J"], abs_tol=1e-6
    ):
        raise ValueError("changed joint targets")
    stats = data["batches"][b["batch"]]
    for saved, prefix in ((a, "original_"), (b, "")):
        if saved["ranking"]["pairs"] != sum(
            z[prefix + "pairs"] for z in stats.values()
        ):
            raise ValueError("changed pair count")
        if saved["pairs_A"] != sum(
            z[prefix + "pairs"] for z in data["batches"]["A"].values()
        ):
            raise ValueError("changed first batch")
        for role, z in stats.items():
            if not math.isclose(
                saved["ranking"][role + "_rank_mass"], z[prefix + "mass"], abs_tol=1e-10
            ):
                raise ValueError("changed ranking weights")
    if b["ranking"]["ranked"] != sum(z["ranked"] for z in stats.values()):
        raise ValueError("changed menu count")


def check_previous():
    if not (PREV / "blend.complete").is_file():
        raise ValueError("missing eight-draw control")
    verify(PREV, verify_control, BASE)
    if (OUT / "V9/summary.json").is_file():
        preflight(*prepare_eight(output=OUT))


def finish(out):
    training = preflight(*prepare_eight(output=out))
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
        weighted_rank=True,
        joint_win_rank=True,
        eval_jobs=2,
        finalize=finish,
    )
