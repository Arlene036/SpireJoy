"""V9.22. Vary the attribution horizon only, keeping the eight-turn evaluation."""

import json
import math
from pathlib import Path

from v9_collect import ROOT, digest
from v99_draft import run as transfer
from v910_collect import SECOND
from v915_run import CONTROL, ROLLS, run
from v921_run import write
from v922_window import training, validation

OUT = Path("runs/v922")
NAME = "V9.22"


def compare(
    before,
    after,
    *,
    modes=("mean", "mean_full"),
    combat_lams=(0.95, 0.95),
    selectors=None,
):
    """The outcome labels and derived ranks can change, the samples cannot."""
    if (before["boss_pool"], after["boss_pool"]) != modes:
        raise ValueError("wrong scoring windows")
    if tuple(x.get("combat_lam", 0.95) for x in (before, after)) != combat_lams:
        raise ValueError("unexpected Combat GAE lambda")
    if selectors is None:
        selectors = (before["pair_selector"],) * 2
    if (before["pair_selector"], after["pair_selector"]) != selectors:
        raise ValueError("changed setting pair_selector")
    for key in (
        "alpha",
        "rank_alpha",
        "source",
        "calibration",
        "build_lam",
        "fix_spread",
        "epoch",
        "batch",
        "suffix_temperature",
        "all_suffix_rewards",
        "build_head_lr_multiplier",
        "tail",
        "fixed_bias",
    ):
        if before[key] != after[key]:
            raise ValueError(f"changed setting {key}")
    if any(
        after.get(k)
        for k in (
            "reset_build_momentum",
            "private_rank",
            "diagnostic_rank",
            "confirmation_sha256",
            "relative_rank",
            "reward_spread",
            "build_block_lr_multiplier",
            "training_blocks",
        )
    ):
        raise ValueError("additional treatment")
    if after["gradient"]["coef"] <= 0:
        raise ValueError("missing ranking signal")

    def counts(batch):
        return {k: v for k, v in batch.items() if not k.endswith("_J")}

    for key in ("training", "training_A"):
        if counts(before[key]) != counts(after[key]):
            raise ValueError("changed trajectories")
    for key in ("weight", "draws", "heated_draws"):
        if before["ppo"][key] != after["ppo"][key]:
            raise ValueError("changed sample budget")
    if after["epoch"] == 1:
        # A different Combat trace decay changes both bootstrapped value targets.
        keys = (
            ("entropy", "mse_W") if combat_lams[0] == combat_lams[1] else ("entropy",)
        )
        for key in keys:
            if not math.isclose(before["ppo"][key], after["ppo"][key], abs_tol=1e-6):
                raise ValueError("changed source policy or win targets")


def check_counts(
    stats,
    control,
    trial,
    *,
    keys=(("score8_sum", "pairs8"), ("score_full_sum", "pairs_full")),
):
    for label, rows in stats.items():
        for folder, score_key, rank_key in (
            (control, *keys[0]),
            (trial, *keys[1]),
        ):
            for sub in ("epoch1", "epoch3") if label == "A" else ("epoch2", "V9"):
                data = json.loads((folder / sub / "summary.json").read_text())
                if data["batch"] != label or data["calibration"] != digest(
                    ROOT / "calibration.json"
                ):
                    raise ValueError("changed batch or calibration")
                for role, row in rows.items():
                    if not math.isclose(
                        data["training"][role + "_J"],
                        row["parents"][score_key],
                        abs_tol=1e-10,
                    ):
                        raise ValueError("inconsistent natural returns")
                for target, key in (
                    (data["training"], "options"),
                    (data["training"], "menus"),
                    (data["ranking"], "pairs"),
                ):
                    expected = sum(
                        row["comparisons"][rank_key if key == "pairs" else key]
                        for row in rows.values()
                    )
                    if target[key] != expected:
                        raise ValueError("inconsistent coverage or pair count")


def finish(out):
    table = json.loads((ROOT / "calibration.json").read_text())
    audit = training(table)
    check_counts(audit, CONTROL.parent, out)
    # Both frozen policies are compared on both reference and full-fight labels.
    # The common runner already computes the reference labels and reference WM.
    transfer(
        CONTROL,
        out / "V9",
        out,
        second=SECOND,
        second_folder=ROLLS / "B",
        first_folder=ROLLS / "A",
        boss_pool="mean_full",
        tail=True,
    )
    write(
        out / "windows.json",
        {"training": audit, "evaluation": validation(out, NAME, table)},
    )
    (out / "windows.complete").write_text("ok\n")


if __name__ == "__main__":
    run(OUT, NAME, compare, boss_pool="mean_full", finalize=finish)
