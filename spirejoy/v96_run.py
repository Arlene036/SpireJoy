"""Change only the continuation policy at card-reward screens after each fork."""

import fcntl
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from time import monotonic

import torch

from v9_collect import PANEL, PARENT, ROLES, collect, read, weights
from v9_run import done
from v9_train import step
from v91_collect import SOURCE, verify
from v91_run import local_panel
from v92_rank import stable_pairs
from v93_run import BLOCK, prepare
from v94_run import CONTROL as GRID
from v94_run import MODEL as REF
from v94_run import OUT as REFERENCE
from v95_run import MODEL as CONTROL
from v95_run import OUT as PREV
from v95_run import SCALE

OUT = Path("runs/v96")
MODEL = OUT / "V9"
SIM = OUT / "build/release/examples/v9"


def compare(old, new):
    """A paired suffix can diverge only once a first autonomous reward has appeared."""
    if old["fork"] != new["fork"]:
        raise ValueError("misaligned intervention")
    if new["explore"][0] != 4:
        raise ValueError("invalid temperature")
    n, rare = new["explore"][1]
    if n != len(new["picks"]) or not 0 <= rare <= n:
        raise ValueError("coverage count mismatch")
    x, y = old["picks"], new["picks"]
    if bool(x) != bool(y) or (x and x[0][:3] != y[0][:3]):
        raise ValueError("diverged before the first reward")
    if not x:
        for key in ("won", "floor", "bosses", "deck", "counts", "removals"):
            if old[key] != new[key]:
                raise ValueError("unheated suffix changed")
    return Counter(
        suffixes=1,
        with_reward=int(bool(x)),
        first_changed=int(bool(x) and x[0][3] != y[0][3]),
        rare_actions=rare,
        decisions=n,
        old_wins=int(old["won"]),
        new_wins=int(new["won"]),
    )


def gather():
    if not done(CONTROL) or not (PREV / "evaluated").exists():
        raise ValueError("control unavailable")
    if shutil.disk_usage(OUT).free < 20 * 1024**3:
        raise OSError("insufficient free disk")
    records, plans = prepare()
    tasks = collect(
        OUT / "train",
        weights(SOURCE),
        BLOCK,
        "explore4",
        5,
        menus=plans["context"],
        executable=SIM,
    )
    verify(tasks, records, plans["context"])
    counts = {r: Counter() for r in ROLES}
    for r, _, path in tasks:
        a = read(GRID / "train" / path.name)
        b = read(path)
        if a[0] != b[0]:
            raise ValueError("parent changed")
        for old, new in zip(a[1:], b[1:], strict=True):
            counts[r].update(compare(old, new))
    (OUT / "exposure.json").write_text(json.dumps(counts, indent=2) + "\n")
    print("exposure", counts, flush=True)
    return tasks


def train(tasks):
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
        )
    if not done(MODEL):
        raise ValueError("incomplete checkpoint")
    a, b = [json.loads((p / "summary.json").read_text()) for p in (CONTROL, MODEL)]
    for k in (
        "source",
        "calibration",
        "pair_selector",
        "alpha",
        "rank_alpha",
        "build_lam",
        "build_head_lr_multiplier",
    ):
        if a[k] != b[k]:
            raise ValueError("different treatment: " + k)
    for k in ("menus", "options", "suffixes", "Ironclad_starts", "Silent_starts"):
        if a["training"][k] != b["training"][k]:
            raise ValueError("unequal budget: " + k)
    if (
        b["ppo"]["heated_draws"] <= 0
        or b["ppo"]["draws"] != a["ppo"]["draws"]
        or b["suffix_temperature"] != 4
    ):
        raise ValueError("incorrect PPO exposure")


def assess():
    from v9_eval import matched, report
    from v94_switches import inspect

    actors = {
        k: weights(p)
        for k, p in {
            "V8-B": PARENT,
            "V9": SOURCE,
            "V9.4": REF,
            "V9.5": CONTROL,
            "V9.6": MODEL,
        }.items()
    }
    paths = {
        "V8-B": local_panel(PARENT, REFERENCE / "reference/V8-B"),
        "V9": local_panel(SOURCE, REFERENCE / "reference/V9"),
        "V9.4": local_panel(REF, REFERENCE / "eval"),
        "V9.5": local_panel(CONTROL, PREV / "eval"),
        "V9.6": collect(OUT / "eval", actors["V9.6"], PANEL, "eval", 5),
    }
    if (
        len(
            {
                json.loads((items[0][2].parent / "config.json").read_text())[1]
                for items in paths.values()
            }
        )
        != 1
    ):
        raise ValueError("different evaluator")
    report(paths, OUT / "paired", anchor="V9.5")
    matched(actors, OUT / "menus.json", anchor="V9.5")
    matched(actors, OUT / "menus-v8.json")
    inspect(CONTROL, MODEL, OUT, "V9.6")
    (OUT / "evaluated").write_text("ok\n")


if __name__ == "__main__":
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "fit.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT / "evaluated").exists():
            print("PID", os.getpid(), flush=True)
            start = monotonic()
            jobs = gather()
            print("gather seconds", monotonic() - start, flush=True)
            start = monotonic()
            train(jobs)
            print("training seconds", monotonic() - start, flush=True)
            start = monotonic()
            assess()
            print("assessment seconds", monotonic() - start, flush=True)
