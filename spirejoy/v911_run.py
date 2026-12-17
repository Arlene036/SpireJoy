"""Train on the two-encounter mean. Keep both peak and mean evaluations frozen."""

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
from v910_collect import OUT as PREV
from v910_collect import SECOND
from v910_run import MODEL as CONTROL
from v910_run import PREV as SHARED
from v910_run import check_collection, check_lineage

OUT = Path("runs/v911")
MODEL = OUT / "V9"


def verify_epoch(peak, mean):
    if mean["boss_pool"] != "mean" or peak.get("boss_pool", "peak") != "peak":
        raise ValueError("wrong aggregation")
    for k in (
        "source",
        "calibration",
        "alpha",
        "rank_alpha",
        "build_lam",
        "fix_spread",
        "suffix_temperature",
        "all_suffix_rewards",
        "build_head_lr_multiplier",
        "pair_selector",
        "epoch",
    ):
        if peak[k] != mean[k]:
            raise ValueError(f"treatment mismatch {k}")
    if peak.get("batch", "A") != mean["batch"]:
        raise ValueError("batch mismatch")
    for k, v in peak["training"].items():
        if not k.endswith("_J") and mean["training"][k] != v:
            raise ValueError(f"sample mismatch {k}")
    if any(
        peak["ppo"][key] != mean["ppo"][key]
        for key in ("draws", "heated_draws", "weight")
    ):
        raise ValueError("different PPO draws")


def verify():
    parent = SOURCE
    for epoch in range(1, 5):
        control = (
            SHARED / "epoch1"
            if epoch == 1
            else (PREV / f"epoch{epoch}" if epoch < 4 else CONTROL)
        )
        trial = OUT / f"epoch{epoch}" if epoch < 4 else MODEL
        if not done(trial) or not done(control):
            raise ValueError("missing checkpoint")
        a, b = [json.loads((m / "summary.json").read_text()) for m in (control, trial)]
        if b["parent"] != list(map(digest, weights(parent))):
            raise ValueError("different optimizer trajectory")
        verify_epoch(a, b)
        parent = trial


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "fit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "complete").is_file():
            verify()
            return
        check_collection()
        check_lineage()
        start = monotonic()
        if not done(MODEL):
            train(
                out=OUT,
                fix_spread=True,
                alternate=(SECOND, None),
                second_folder=PREV,
                boss_pool="mean",
            )
            print("training seconds", monotonic() - start, flush=True)
        verify()
        start = monotonic()
        for mode in ("peak", "mean"):
            path = "draft.json" if mode == "peak" else "mean-draft.json"
            if not (OUT / path).is_file():
                transfer(
                    CONTROL,
                    MODEL,
                    OUT,
                    second=SECOND,
                    second_folder=PREV,
                    boss_pool=mode,
                )
        if not (OUT / "audit.json").is_file():
            assess(out=OUT, prev=PREV, name="V9.11", anchor="V9.10")
        if not (OUT / "scale.json").is_file():
            scale(CONTROL, MODEL, OUT, "V9.11")
        pooled(OUT, CONTROL, MODEL, "V9.10", "V9.11")
        bosses(OUT, MODEL, CONTROL, "V9.11", "V9.10")
        dest = OUT / "blockB"
        dest.mkdir(exist_ok=True)
        if not (dest / "audit.json").exists():
            audit(MODEL, CONTROL, dest, folder=PREV, block=SECOND)
        print("assessment seconds", monotonic() - start, flush=True)
        (OUT / "complete").write_text("ok\n")


if __name__ == "__main__":
    main()
