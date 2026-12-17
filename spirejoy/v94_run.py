"""One paired update on the locked context grid, changing only the Build GAE trace."""

import fcntl
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from v9_collect import PANEL, PARENT, ROLES, collect, digest, weights
from v9_run import done
from v9_train import step
from v91_collect import SOURCE, verify
from v91_run import local_panel
from v92_rank import stable_pairs
from v93_context import OUT as PREV
from v93_run import BLOCK, prepare

OUT = Path("runs/v94")
MODEL = OUT / "V9"
CONTROL = PREV / "context"


def training_grid():
    rows, schedules = prepare()
    folder = CONTROL / "train"
    cfg = json.loads((folder / "config.json").read_text())
    tasks = [(r, s, folder / f"{r}-{s}.gz") for s in BLOCK for r in ROLES]
    expected = [[r, s, schedules["context"][r, s]] for r, s, _ in tasks]
    if cfg[0] != "train" or cfg[2:] != [
        *map(digest, weights(SOURCE)),
        list(BLOCK),
        expected,
    ]:
        raise ValueError("unmatched rollout grid")
    verify(tasks, rows, schedules["context"])
    return tasks


def train():
    if not done(CONTROL / "V9") or not (PREV / "evaluated").exists():
        raise ValueError("incomplete control")
    tasks = training_grid()
    if not done(MODEL):
        step(
            tasks,
            SOURCE,
            OUT,
            ["V9"],
            BLOCK.start,
            select_pairs=stable_pairs,
            build_lam=1.0,
        )
    if not done(MODEL):
        raise ValueError("incomplete trace update")
    old, new = [
        json.loads((d / "summary.json").read_text()) for d in (CONTROL / "V9", MODEL)
    ]
    if old.get("build_lam", 0.97) != 0.97 or new["build_lam"] != 1.0:
        raise ValueError("unexpected trace settings")
    for key in (
        "training",
        "calibration",
        "source",
        "pair_selector",
        "alpha",
        "rank_alpha",
    ):
        if old[key] != new[key]:
            raise ValueError(f"unmatched {key}")
    for section, fields in (("ranking", old["ranking"]), ("ppo", ("draws", "entropy"))):
        for key in fields:
            if not np.isclose(old[section][key], new[section][key], atol=1e-7):
                raise ValueError(f"unmatched {section}.{key}")


def evaluate():
    from v9_eval import matched, report

    refs = {
        "V8-B": PARENT,
        "V9": SOURCE,
        "ID": PREV / "identity/V9",
        "V9.3": CONTROL / "V9",
        "V9.4": MODEL,
    }
    actors = {k: weights(d) for k, d in refs.items()}
    trial = collect(OUT / "eval", actors["V9.4"], PANEL, "eval", 5)
    if not (OUT / "verified.json").exists():
        print("Evaluation cached, run v94_verify.py before comparison")
        return
    check = json.loads((OUT / "verified.json").read_text())
    if any(
        check[tag]["identical"] != len(PANEL) * len(ROLES) for tag in ("V8-B", "V9")
    ):
        raise ValueError("archived evaluation mismatch")
    runs = {
        "V8-B": local_panel(PARENT, OUT / "reference/V8-B"),
        "V9": local_panel(SOURCE, OUT / "reference/V9"),
        "ID": local_panel(refs["ID"], PREV / "identity/eval"),
        "V9.3": local_panel(CONTROL / "V9", CONTROL / "eval"),
        "V9.4": trial,
    }
    if (
        len(
            {
                json.loads((tasks[0][2].parent / "config.json").read_text())[1]
                for tasks in runs.values()
            }
        )
        > 1
    ):
        raise ValueError("evaluation actor changed")
    report(runs, OUT / "paired", anchor="V9.3")
    matched(actors, OUT / "menus.json", anchor="V9.3")
    matched(actors, OUT / "menus-v8.json")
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
