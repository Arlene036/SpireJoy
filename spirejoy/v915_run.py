"""Compare menu scale control with identical V9.14 data and optimizer."""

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
from v913_run import OUT as ROLLS
from v913_run import check_data
from v914_run import MODEL as CONTROL
from v914_run import OUT as PREV
from v914_run import check_matched
from v914_run import verify as verify_control

OUT = Path("runs/v915")
MODEL = OUT / "V9"


def compare(a, b):
    if (
        a.get("reward_spread")
        or b.get("reward_spread") is not True
        or not all(x.get("fixed_bias") and x.get("tail") for x in (a, b))
    ):
        raise ValueError("incorrect scale treatment")
    check_matched(a, b)


def verify():
    parent = SOURCE
    for i, sub in enumerate(("epoch1", "epoch2", "epoch3", "V9"), 1):
        control, trial = PREV / sub, OUT / sub
        if not done(control) or not done(trial):
            raise ValueError("unfinished checkpoint")
        a, b = [json.loads((m / "summary.json").read_text()) for m in (control, trial)]
        if b["epoch"] != i or b["parent"] != list(map(digest, weights(parent))):
            raise ValueError("bad checkpoint lineage")
        compare(a, b)
        parent = trial


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (PREV / "complete").is_file():
            raise ValueError("missing control")
        verify_control()
        if not (OUT / "complete").is_file():
            print("Checking frozen ABAB data", flush=True)
            check_data()
            start = monotonic()
            if not done(MODEL):
                train(
                    out=OUT,
                    fix_spread=True,
                    alternate=(SECOND, None),
                    second_folder=ROLLS / "B",
                    boss_pool="mean",
                    tail=True,
                    fixed_bias=True,
                    reward_spread=True,
                    rollout_folder=ROLLS,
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
                    second_folder=ROLLS / "B",
                    first_folder=ROLLS / "A",
                    boss_pool="mean",
                    tail=True,
                )
            if not (OUT / "audit.json").exists():
                assess(
                    out=OUT,
                    prev=PREV,
                    name="V9.15",
                    anchor="V9.14",
                    rollout_folder=ROLLS,
                )
            if not (OUT / "scale.json").exists():
                scale(CONTROL, MODEL, OUT, "V9.15")
            pooled(OUT, CONTROL, MODEL, "V9.14", "V9.15")
            bosses(
                OUT,
                MODEL,
                CONTROL,
                "V9.15",
                "V9.14",
                first=ROLLS / "A",
                second=ROLLS / "B",
            )
            dest = OUT / "blockB"
            dest.mkdir(exist_ok=True)
            audit(MODEL, CONTROL, dest, folder=ROLLS / "B", block=SECOND)
            motion(OUT, CONTROL, MODEL, "V9.15")
            print("assessment seconds", monotonic() - start, flush=True)
            (OUT / "complete").write_text("ok\n")
        verify()
        if not (OUT / "usage.complete").exists():
            from v9_usage import run as report_usage

            report_usage(OUT, "V9.15", PREV, "V9.14")
            (OUT / "usage.complete").write_text("ok\n")


if __name__ == "__main__":
    main()
