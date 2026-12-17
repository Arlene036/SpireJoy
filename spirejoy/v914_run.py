"""Hold exploration bias fixed across PPO updates on the same sampled menus."""

import fcntl
import json
from pathlib import Path
from time import monotonic

import torch

from v9_collect import digest, weights
from v9_run import done
from v97_audit import run as audit
from v98_pooled import run as pooled
from v98_run import SOURCE, assess, train
from v98_scale import run as scale
from v99_draft import run as transfer
from v910_boss import run as bosses
from v910_collect import SECOND
from v911_audit import run as motion
from v913_run import MODEL as CONTROL
from v913_run import OUT as PREV
from v913_run import check_data
from v913_run import verify as verify_control

OUT = Path("runs/v914")
MODEL = OUT / "V9"


def compare(before, after):
    if (
        before.get("fixed_bias")
        or after.get("fixed_bias") is not True
        or not before["tail"]
    ):
        raise ValueError("wrong exploration treatment")
    check_matched(before, after)


def check_matched(before, after):
    for key in (
        "alpha",
        "rank_alpha",
        "source",
        "calibration",
        "build_lam",
        "fix_spread",
        "epoch",
        "batch",
        "pair_selector",
        "suffix_temperature",
        "all_suffix_rewards",
        "build_head_lr_multiplier",
        "boss_pool",
        "tail",
        "training",
        "training_A",
        "pairs_A",
    ):
        if before[key] != after[key]:
            raise ValueError(f"changed training setting {key}")
    if before.get("reset_build_momentum") or after.get("reset_build_momentum"):
        raise ValueError("changed optimizer")
    for key in ("menus", "ranked", "pairs", "double_win_4x", "double_win_repeats"):
        if before["ranking"][key] != after["ranking"][key]:
            raise ValueError("changed ranking labels")
    for key in ("draws", "heated_draws", "weight"):
        if before["ppo"][key] != after["ppo"][key]:
            raise ValueError("changed PPO budget")
    if before["epoch"] == 1:
        for key in ("policy", "entropy", "mse_W", "mse_J"):
            if not abs(before["ppo"][key] - after["ppo"][key]) < 1e-5:
                raise ValueError("behavior anchor mismatch")


def verify():
    parent = SOURCE
    for epoch in range(1, 5):
        sub = f"epoch{epoch}" if epoch < 4 else "V9"
        before, after = PREV / sub, OUT / sub
        if not done(before) or not done(after):
            raise ValueError("missing checkpoint")
        a, b = [json.loads((x / "summary.json").read_text()) for x in (before, after)]
        if b["epoch"] != epoch or b["parent"] != list(map(digest, weights(parent))):
            raise ValueError("bad checkpoint lineage")
        compare(a, b)
        parent = after


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "fit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "complete").is_file():
            verify()
            return
        if not (PREV / "complete").is_file():
            raise ValueError("missing control")
        print("Checking both frozen panels", flush=True)
        check_data()
        verify_control()
        start = monotonic()
        if not done(MODEL):
            train(
                out=OUT,
                fix_spread=True,
                alternate=(SECOND, None),
                second_folder=PREV / "B",
                boss_pool="mean",
                tail=True,
                fixed_bias=True,
                rollout_folder=PREV,
            )
            print("training seconds", monotonic() - start, flush=True)
        verify()
        start = monotonic()
        if not (OUT / "mean-draft.json").exists():
            transfer(
                CONTROL,
                MODEL,
                OUT,
                second=SECOND,
                second_folder=PREV / "B",
                first_folder=PREV / "A",
                boss_pool="mean",
                tail=True,
            )
        if not (OUT / "audit.json").is_file():
            assess(
                out=OUT, prev=PREV, name="V9.14", anchor="V9.13", rollout_folder=PREV
            )
        if not (OUT / "scale.json").exists():
            scale(CONTROL, MODEL, OUT, "V9.14")
        pooled(OUT, CONTROL, MODEL, "V9.13", "V9.14")
        bosses(
            OUT, MODEL, CONTROL, "V9.14", "V9.13", first=PREV / "A", second=PREV / "B"
        )
        second = OUT / "blockB"
        second.mkdir(exist_ok=True)
        audit(MODEL, CONTROL, second, folder=PREV / "B", block=SECOND)
        motion(OUT, CONTROL, MODEL, "V9.14")
        print("assessment seconds", monotonic() - start, flush=True)
        (OUT / "complete").write_text("ok\n")


if __name__ == "__main__":
    main()
