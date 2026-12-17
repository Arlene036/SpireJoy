"""One update from the fixed V9-3 endpoint. Diagnostic/test data stay outside step."""

import fcntl
import json
from time import monotonic

import torch

from v9_collect import (
    PANEL,
    PARENT,
    ROLES,
    ROOT,
    collect,
    digest,
    read,
    recorded_actor,
    weights,
)
from v9_run import done
from v9_train import step
from v91_collect import OUT, SOURCE, STARTS, verify

MODEL = OUT / "V9"


def local_panel(base, where):
    config = json.loads((where / "config.json").read_text())
    if config[0] != "eval" or config[2:5] != [*map(digest, weights(base)), list(PANEL)]:
        raise ValueError("comparison panel mismatch")
    return [(r, s, where / f"{r}-{s}.gz") for s in PANEL for r in ROLES]


def train():
    if not (OUT / "train.complete").exists():
        raise ValueError("incomplete rollout")
    info = OUT / "train" / "config.json"
    cfg = json.loads(info.read_text())
    if cfg[:5] != [
        "train",
        digest(recorded_actor(info)),
        *map(digest, weights(SOURCE)),
        list(STARTS),
    ]:
        raise ValueError("training source changed")
    menus = {(r, s): ids for r, s, ids in cfg[-1]}
    tasks = [(r, s, OUT / "train" / f"{r}-{s}.gz") for s in STARTS for r in ROLES]
    natural = {(r, s): read(OUT / "census" / p.name)[0] for r, s, p in tasks}
    verify(tasks, natural, menus)
    if not done(MODEL):
        step(tasks, SOURCE, OUT, ["V9"], STARTS.start)
    if not done(MODEL) or json.loads((MODEL / "summary.json").read_text())[
        "source"
    ] != list(map(digest, weights(SOURCE))):
        raise ValueError("checkpoint mismatch")


def assess():
    from v9_eval import matched, report

    refs = {"V8-B": PARENT, "V9": SOURCE, "V9.1": MODEL}
    actors = {k: weights(v) for k, v in refs.items()}
    matched(actors, OUT / "menus.json", anchor="V9")
    matched(actors, OUT / "menus-v8.json")
    panels = {
        "V8-B": local_panel(PARENT, ROOT / "pilot" / "V8-B"),
        "V9": local_panel(SOURCE, ROOT / "quick-4" / "V9"),
        "V9.1": collect(OUT / "eval", actors["V9.1"], PANEL, "eval", 8),
    }
    metrics = report(panels, OUT / "paired", anchor="V9")
    for r in ROLES:
        print(r, metrics[r]["policies"]["V9.1"], flush=True)
    (OUT / "evaluated").write_text("ok\n")


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (OUT / "fit.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = monotonic()
        train()
        print("fit seconds", monotonic() - start, flush=True)
        evaluation = monotonic()
        assess()
        print("evaluation seconds", monotonic() - evaluation, flush=True)
