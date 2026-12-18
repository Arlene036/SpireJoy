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


def verify(out=OUT, check=compare, prev=PREV):
    parent = SOURCE
    for i, sub in enumerate(("epoch1", "epoch2", "epoch3", "V9"), 1):
        control, trial = prev / sub, out / sub
        if not done(control) or not done(trial):
            raise ValueError("unfinished checkpoint")
        a, b = [json.loads((m / "summary.json").read_text()) for m in (control, trial)]
        if b["epoch"] != i or b["parent"] != list(map(digest, weights(parent))):
            raise ValueError("bad checkpoint lineage")
        check(a, b)
        parent = trial


def run(
    out,
    name,
    check,
    *,
    finalize=None,
    boss_pool="mean",
    previous=None,
    wait_for_eval=None,
    eval_jobs=None,
    **treatment,
):
    if previous is None:
        prev, anchor, control_pool, check_previous = (
            PREV,
            "V9.14",
            "mean",
            verify_control,
        )
    else:
        prev, anchor, control_pool, check_previous = previous
    if (control_pool, boss_pool) not in {
        ("mean", "mean"),
        ("mean", "mean_full"),
        ("mean_full", "mean_effect"),
        ("mean_effect", "mean_curve"),
        ("mean_curve", "mean_curve"),
        ("mean_curve", "mean_blend"),
        ("mean_blend", "mean_blend"),
        ("mean_blend", "mean_chain"),
        ("mean_chain", "mean_chain"),
        ("mean_chain", "mean_reuse"),
        ("mean_reuse", "mean_reuse"),
    }:
        raise ValueError("expected a matched two-boss control")
    control = CONTROL if prev == PREV else prev / "V9"
    model = out / "V9"
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if wait_for_eval is None and not (prev / "complete").is_file():
            raise ValueError("missing control")
        check_previous()
        if not (out / "complete").is_file():
            print("Checking frozen ABAB data", flush=True)
            check_data()
            start = monotonic()
            if not done(model):
                train(
                    out=out,
                    fix_spread=True,
                    alternate=(SECOND, None),
                    second_folder=ROLLS / "B",
                    boss_pool=boss_pool,
                    tail=True,
                    fixed_bias=True,
                    **treatment,
                    rollout_folder=ROLLS,
                )
                print("training seconds", monotonic() - start, flush=True)
            verify(out, check, prev)
            if wait_for_eval is not None:
                wait_for_eval()
            start = monotonic()
            if not (out / f"{control_pool}-draft.json").exists():
                transfer(
                    control,
                    model,
                    out,
                    second=SECOND,
                    second_folder=ROLLS / "B",
                    first_folder=ROLLS / "A",
                    boss_pool=control_pool,
                    tail=True,
                )
            if not (out / "audit.json").exists():
                assess(
                    out=out,
                    prev=prev,
                    name=name,
                    anchor=anchor,
                    rollout_folder=ROLLS,
                    eval_jobs=eval_jobs,
                )
            if not (out / "scale.json").exists():
                scale(control, model, out, name)
            pooled(out, control, model, anchor, name)
            bosses(
                out,
                model,
                control,
                name,
                anchor,
                first=ROLLS / "A",
                second=ROLLS / "B",
            )
            dest = out / "blockB"
            dest.mkdir(exist_ok=True)
            audit(model, control, dest, folder=ROLLS / "B", block=SECOND)
            motion(out, control, model, name)
            print("assessment seconds", monotonic() - start, flush=True)
            (out / "complete").write_text("ok\n")
        verify(out, check, prev)
        if not (out / "usage.complete").exists():
            from v9_usage import run as report_usage

            report_usage(out, name, prev, anchor)
            from v915_layers import run as layer_audit

            (out / "layers.json").write_text(
                json.dumps(layer_audit(prev, out), indent=2, allow_nan=False) + "\n"
            )
            (out / "usage.complete").write_text("ok\n")
        # Finish diagnostics before yielding the lock to queued replay readers.
        # This also runs on resume after the evaluation markers were written.
        if finalize is not None:
            finalize(out)


def main():
    run(OUT, "V9.15", compare, reward_spread=True)


if __name__ == "__main__":
    main()
