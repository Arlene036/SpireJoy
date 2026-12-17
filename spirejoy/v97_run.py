"""Isolate retention of all suffix rewards at fixed total PPO weight."""

import fcntl
import json
import math
from time import monotonic

import torch

from v9_collect import PANEL, PARENT, collect, weights
from v9_run import done
from v9_train import step
from v91_run import local_panel
from v92_rank import stable_pairs
from v96_run import BLOCK, REFERENCE, SCALE, SOURCE
from v96_run import MODEL as CONTROL
from v96_run import OUT as PREV
from v97_collect import OUT, gather

MODEL = OUT / "V9"


def validate(old, new, total):
    for field in (
        "training",
        "alpha",
        "build_lam",
        "rank_alpha",
        "source",
        "pair_selector",
        "suffix_temperature",
        "build_head_lr_multiplier",
        "calibration",
    ):
        if old[field] != new[field]:
            raise ValueError("changed control: " + field)
    for field in ("pairs", "ranked", "correct_before", "double_win_4x", "menus"):
        if old["ranking"][field] != new["ranking"][field]:
            raise ValueError("changed rank sample")
    a, b = old["ppo"], new["ppo"]
    if (
        not new["all_suffix_rewards"]
        or b["heated_draws"] != total
        or b["draws"] - total != a["draws"] - a["heated_draws"]
        or not math.isclose(b["weight"], a["draws"], abs_tol=1e-3)
    ):
        raise ValueError("changed PPO sample or mass")


def train():
    with (OUT / "gather.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (OUT / "replay.json").exists():
            raise ValueError("complete the paired replay before training")
        tasks, total = gather()
    if not done(MODEL):
        step(
            tasks,
            SOURCE,
            OUT,
            ["V9"],
            BLOCK.start,
            select_pairs=stable_pairs,
            build_lam=1.0,
            head_scale=SCALE,
            suffix_temperature=4.0,
            dense=True,
        )
    if not done(MODEL):
        raise ValueError("missing checkpoint")
    validate(
        *(json.loads((p / "summary.json").read_text()) for p in [CONTROL, MODEL]), total
    )


def assess():
    from v9_eval import matched, report
    from v94_switches import inspect
    from v95_repeat import DEST
    from v96_repeat import run

    actors = {
        k: weights(m)
        for k, m in {"V8-B": PARENT, "V9.6": CONTROL, "V9.7": MODEL}.items()
    }
    paths = {
        "V8-B": local_panel(PARENT, REFERENCE / "reference/V8-B"),
        "V9.6": local_panel(CONTROL, PREV / "eval"),
        "V9.7": collect(OUT / "eval", actors["V9.7"], PANEL, "eval", 4),
    }
    if (
        len(
            {
                json.loads((x[0][2].parent / "config.json").read_text())[1]
                for x in paths.values()
            }
        )
        != 1
    ):
        raise ValueError("different evaluator")
    report(paths, OUT / "paired", anchor="V9.6")
    matched(actors, OUT / "menus.json", anchor="V9.6")
    matched(actors, OUT / "menus-v8.json")
    inspect(CONTROL, MODEL, OUT, "V9.7")
    (OUT / "evaluated").write_text("ok\n")
    run(
        OUT,
        "V9.7",
        MODEL,
        {"V8-B": (DEST / "V8-B", PARENT), "V9.6": (PREV / "repeat/V9.6", CONTROL)},
        "V9.6",
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    with (OUT / "fit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT / "repeat/evaluated").exists():
            start = monotonic()
            train()
            print(
                "wait, replay checks and training seconds",
                monotonic() - start,
                flush=True,
            )
            start = monotonic()
            assess()
            print("assessment seconds", monotonic() - start, flush=True)
