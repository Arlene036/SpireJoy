"""A paired joint update experiment on inherited first moments in the Build head."""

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
from v910_collect import OUT as SECOND_FOLDER
from v910_collect import SECOND
from v910_run import check_collection
from v911_audit import run as motion
from v911_run import MODEL as CONTROL
from v911_run import OUT as PREV
from v911_run import verify as verify_control

OUT = Path("runs/v912")
MODEL = OUT / "V9"


def compare(a, b):
    if (
        a.get("reset_build_momentum", False)
        or b.get("reset_build_momentum") is not True
    ):
        raise ValueError("wrong optimizer treatment")
    if a["boss_pool"] != "mean" or b["boss_pool"] != "mean":
        raise ValueError("wrong reward aggregation")
    for key in (
        "alpha",
        "rank_alpha",
        "source",
        "calibration",
        "build_lam",
        "fix_spread",
        "epoch",
        "batch",
        "training",
        "training_A",
        "pairs_A",
        "pair_selector",
        "suffix_temperature",
        "all_suffix_rewards",
        "build_head_lr_multiplier",
    ):
        if a[key] != b[key]:
            raise ValueError(f"different treatment {key}")
    if any(
        a["ppo"][k] != b["ppo"][k] for k in ("draws", "weight", "heated_draws")
    ) or any(
        a["ranking"][k] != b["ranking"][k]
        for k in ("ranked", "pairs", "menus", "double_win_4x")
    ):
        raise ValueError("different samples")
    if b["epoch"] == 1:
        if (
            b["removed"]["norm_before"] <= 0
            or b["removed"]["head_tensors"] != 6
            or a["ppo"] != b["ppo"]
            or a["ranking"] != b["ranking"]
            or a["gradient"] != b["gradient"]
        ):
            raise ValueError(
                "step one must use identical gradients and remove prior momentum"
            )
    elif "removed" in b:
        raise ValueError("unexpected additional reset")


def verify():
    parent = SOURCE
    for epoch in range(1, 5):
        sub = f"epoch{epoch}" if epoch < 4 else "V9"
        reference, trial = PREV / sub, OUT / sub
        if not done(reference) or not done(trial):
            raise ValueError("incomplete checkpoint")
        a, b = [
            json.loads((p / "summary.json").read_text()) for p in (reference, trial)
        ]
        if b["epoch"] != epoch or b["parent"] != list(map(digest, weights(parent))):
            raise ValueError("checkpoint lineage changed")
        compare(a, b)
        parent = trial


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "fit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "complete").is_file():
            verify()
            return
        if not (PREV / "complete").exists():
            raise ValueError("control incomplete")
        verify_control()
        check_collection()
        start = monotonic()
        if not done(MODEL):
            train(
                out=OUT,
                fix_spread=True,
                alternate=(SECOND, None),
                second_folder=SECOND_FOLDER,
                boss_pool="mean",
                reset_build_momentum=True,
            )
            print("training seconds", monotonic() - start, flush=True)
        verify()
        start = monotonic()
        if not (OUT / "mean-draft.json").is_file():
            transfer(
                CONTROL,
                MODEL,
                OUT,
                second=SECOND,
                second_folder=SECOND_FOLDER,
                boss_pool="mean",
            )
        if not (OUT / "audit.json").is_file():
            assess(out=OUT, prev=PREV, name="V9.12", anchor="V9.11")
        if not (OUT / "scale.json").is_file():
            scale(CONTROL, MODEL, OUT, "V9.12")
        pooled(OUT, CONTROL, MODEL, "V9.11", "V9.12")
        bosses(OUT, MODEL, CONTROL, "V9.12", "V9.11")
        block = OUT / "blockB"
        block.mkdir(exist_ok=True)
        if not (block / "audit.json").exists():
            audit(MODEL, CONTROL, block, folder=SECOND_FOLDER, block=SECOND)
        motion(OUT, CONTROL, MODEL, "V9.12", reset=True)
        print("assessment seconds", monotonic() - start, flush=True)
        (OUT / "complete").write_text("ok\n")


if __name__ == "__main__":
    main()
