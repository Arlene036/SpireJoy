"""A paired experiment with a one-repeat deletion check for training labels."""

import fcntl
import json
from pathlib import Path
from time import monotonic

import numpy as np

from v9_collect import PANEL, PARENT, ROLES, ROOT, collect, digest, read, weights
from v9_data import pairs
from v91_collect import OUT as PREV
from v91_collect import SOURCE, STARTS, verify

OUT = Path("runs/v92")
MODEL = OUT / "V9"


def stable_pairs(grid, alpha):
    """Keep the original vote gate and require the effect after any one omission."""
    selected = pairs(grid, alpha)
    values = (1 - alpha) * grid[:, :, 0] + alpha * grid[:, :, 1]
    result = []
    for i, j in selected:
        diffs = values[:, i] - values[:, j]
        if (diffs.sum() - diffs.max()) / 3 >= 0.10 - 1e-12:
            result.append((i, j))
    return result


def train():
    from v9_run import done
    from v9_train import step

    train_dir = PREV / "train"
    config = json.loads((train_dir / "config.json").read_text())
    actors = list(map(digest, weights(SOURCE)))
    if config[0] != "train" or config[2:5] != [*actors, list(STARTS)]:
        raise ValueError("unexpected rollout collection")
    tasks = [(r, s, train_dir / f"{r}-{s}.gz") for s in STARTS for r in ROLES]
    natural = {(r, s): read(PREV / "census" / p.name)[0] for r, s, p in tasks}
    verify(tasks, natural, {(r, s): ids for r, s, ids in config[-1]})
    if not done(MODEL):
        step(tasks, SOURCE, OUT, ["V9"], STARTS.start, select_pairs=stable_pairs)
    new = json.loads((MODEL / "summary.json").read_text())
    before = json.loads((PREV / "V9/summary.json").read_text())
    if not done(MODEL) or new.get("pair_selector") != stable_pairs.__name__:
        raise ValueError("wrong experiment")
    if new["source"] != actors or any(
        new[k] != before[k]
        for k in ("source", "alpha", "rank_alpha", "training", "calibration")
    ):
        raise ValueError("source or training data changed")
    for k, x in before["ppo"].items():
        if not np.isclose(new["ppo"][k], x):
            raise ValueError("PPO sample mismatch")


def assess():
    from v9_eval import matched, report
    from v91_run import local_panel

    refs = {"V8-B": PARENT, "V9": SOURCE, "V9.1": PREV / "V9", "V9.2": MODEL}
    actors = {k: weights(v) for k, v in refs.items()}
    runs = {
        "V8-B": local_panel(PARENT, ROOT / "pilot" / "V8-B"),
        "V9": local_panel(SOURCE, ROOT / "quick-4" / "V9"),
        "V9.1": local_panel(PREV / "V9", PREV / "eval"),
        "V9.2": collect(OUT / "eval", actors["V9.2"], PANEL, "eval", 8),
    }
    report(runs, OUT / "paired", anchor="V9.1")
    matched(actors, OUT / "menus.json", anchor="V9.1")
    matched(actors, OUT / "menus-v8.json")
    (OUT / "evaluated").write_text("ok\n")


def run():
    import torch

    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "fit.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for fn in (train, assess):
            start = monotonic()
            fn()
            print(fn.__name__, "seconds", monotonic() - start, flush=True)


if __name__ == "__main__":
    run()
