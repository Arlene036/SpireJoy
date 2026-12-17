"""Controlled sensitivity test for the Build action head's optimizer step."""

import fcntl
import json
from pathlib import Path
from time import monotonic

import torch

from v9_collect import PANEL, PARENT, collect, weights
from v9_run import done
from v9_train import restore, step
from v91_collect import SOURCE
from v91_run import local_panel
from v92_rank import stable_pairs
from v93_run import BLOCK
from v94_run import CONTROL, training_grid
from v94_run import MODEL as BASE
from v94_run import OUT as PREV

OUT = Path("runs/v95")
MODEL = OUT / "V9"
SCALE = 32.0


def verify_weights():
    reference, _ = restore(BASE)
    trial, _ = restore(MODEL)
    initial, _ = restore(SOURCE)
    state = initial.state_dict()
    delta = []
    for k, v in trial.state_dict().items():
        ref = reference.state_dict()[k]
        if k.startswith("base.head_ooc."):
            delta.append(float(((v - state[k]) - SCALE * (ref - state[k])).abs().max()))
        elif not torch.equal(v, ref):
            raise ValueError(f"non-head parameter drift in {k}")
    if not delta or max(delta) > 1.0e-5:
        raise ValueError("unexpected Build head step")
    return {
        "lr_multiplier": SCALE,
        "head_tensors": len(delta),
        "max_scale_residual": max(delta),
        "other_tensors_equal": True,
    }


def train():
    if not done(BASE) or not (PREV / "evaluated").exists():
        raise ValueError("incomplete control")
    if not done(MODEL):
        step(
            training_grid(),
            SOURCE,
            OUT,
            ["V9"],
            BLOCK.start,
            select_pairs=stable_pairs,
            build_lam=1.0,
            head_scale=SCALE,
        )
    if not done(MODEL):
        raise ValueError("missing treatment checkpoint")
    old, new = [json.loads((p / "summary.json").read_text()) for p in (BASE, MODEL)]
    if (
        new["build_head_lr_multiplier"] != SCALE
        or old.get("build_head_lr_multiplier", 1.0) != 1.0
    ):
        raise ValueError("wrong learning rate")
    for key in (
        "training",
        "calibration",
        "source",
        "pair_selector",
        "alpha",
        "rank_alpha",
        "build_lam",
        "ranking",
        "ppo",
        "gradient",
    ):
        if old[key] != new[key]:
            raise ValueError(f"unmatched {key}")
    audit = verify_weights()
    print(audit, flush=True)
    (OUT / "weights.json").write_text(json.dumps(audit, indent=2) + "\n")


def evaluate():
    from v9_eval import matched, report
    from v94_switches import inspect

    actors = {
        k: weights(d)
        for k, d in {
            "V8-B": PARENT,
            "V9": SOURCE,
            "V9.3": CONTROL / "V9",
            "V9.4": BASE,
            "V9.5": MODEL,
        }.items()
    }
    runs = {
        "V8-B": local_panel(PARENT, PREV / "reference/V8-B"),
        "V9": local_panel(SOURCE, PREV / "reference/V9"),
        "V9.3": local_panel(CONTROL / "V9", CONTROL / "eval"),
        "V9.4": local_panel(BASE, PREV / "eval"),
        "V9.5": collect(OUT / "eval", actors["V9.5"], PANEL, "eval", 5),
    }
    if (
        len(
            {
                json.loads((tasks[0][2].parent / "config.json").read_text())[1]
                for tasks in runs.values()
            }
        )
        != 1
    ):
        raise ValueError("inconsistent evaluation executable")
    report(runs, OUT / "paired", anchor="V9.4")
    matched(actors, OUT / "menus.json", anchor="V9.4")
    matched(actors, OUT / "menus-v8.json")
    inspect(BASE, MODEL, OUT, "V9.5")
    (OUT / "evaluated").write_text("ok\n")


if __name__ == "__main__":
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "fit.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT / "evaluated").exists():
            for fn in (train, evaluate):
                start = monotonic()
                fn()
                print(fn.__name__, "seconds", monotonic() - start, flush=True)
