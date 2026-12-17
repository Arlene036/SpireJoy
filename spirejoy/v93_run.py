"""Resumable one-step paired experiment. Only the menu schedule changes."""

import fcntl
import json
import os
from datetime import UTC, datetime
from time import monotonic

from v9_collect import PANEL, PARENT, ROLES, ROOT, collect, digest, read, weights
from v91_collect import SOURCE, history, schedule, verify
from v92_rank import OUT as R92
from v92_rank import stable_pairs
from v93_context import OUT, STARTS

BLOCK = STARTS[:8]
ARMS = ("context", "identity")


def status(phase, **extra):
    data = dict(
        phase=phase,
        updated=datetime.now(UTC).isoformat(),
        pid=os.getpid(),
        **extra,
    )
    tmp = OUT / "progress.tmp"
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(OUT / "progress.json")
    print(data, flush=True)


def prepare():
    from v93_schedule import contexts, plan

    cfg = json.loads((OUT / "census/config.json").read_text())
    if cfg[0] != "train" or cfg[2:5] != [*map(digest, weights(SOURCE)), list(STARTS)]:
        raise ValueError("unexpected source")
    tasks = [(r, s, OUT / "census" / f"{r}-{s}.gz") for s in BLOCK for r in ROLES]
    records = {(r, s): read(p)[0] for r, s, p in tasks}
    prior = history()
    profiles = json.loads((OUT / "profiles.json").read_text())
    public = contexts(tasks, profiles)
    original, _, _ = schedule(records, prior, BLOCK)
    new, report = plan(records, public, prior, BLOCK)
    frozen = {
        (r, s): ids for r, s, ids in json.loads((OUT / "schedule.json").read_text())[0]
    }
    if new != frozen or report != json.loads((OUT / "coverage.json").read_text())[0]:
        raise ValueError("coverage plan changed")
    return records, {"identity": original, "context": new}


def run_arm(arm, records, menus):
    from v9_run import done
    from v9_train import step

    base = OUT / arm
    dest = base / "V9"
    status("collect", arm=arm)
    tasks = collect(base / "train", weights(SOURCE), BLOCK, "train", 8, menus=menus)
    verify(tasks, records, menus)
    status("train", arm=arm)
    if not done(dest):
        step(tasks, SOURCE, base, ["V9"], BLOCK.start, select_pairs=stable_pairs)
    summary = json.loads((dest / "summary.json").read_text())
    if (
        not done(dest)
        or summary.get("pair_selector") != stable_pairs.__name__
        or summary["source"] != list(map(digest, weights(SOURCE)))
    ):
        raise ValueError("checkpoint mismatch")
    status("evaluate", arm=arm)
    tasks = collect(base / "eval", weights(dest), PANEL, "eval", 8)
    return dest, tasks, summary


def execute():
    import torch

    from v9_eval import matched, report
    from v91_run import local_panel

    torch.set_num_threads(4)
    status("plan")
    records, menus = prepare()
    result = {}
    for arm in ARMS:
        result[arm] = run_arm(arm, records, menus[arm])
    for key in ("menus", "options", "suffixes", "Ironclad_starts", "Silent_starts"):
        if len({info["training"][key] for _, _, info in result.values()}) != 1:
            raise ValueError("action budget mismatch")
    status("compare")
    refs = {"V8-B": PARENT, "V9": SOURCE, "V9.2": R92 / "V9"}
    runs = {
        "V8-B": local_panel(PARENT, ROOT / "pilot/V8-B"),
        "V9": local_panel(SOURCE, ROOT / "quick-4/V9"),
        "V9.2": local_panel(R92 / "V9", R92 / "eval"),
    }
    for arm, tag in [("identity", "ID"), ("context", "V9.3")]:
        refs[tag], runs[tag], _ = result[arm]
    report(runs, OUT / "paired", anchor="ID")
    actors = {k: weights(d) for k, d in refs.items()}
    matched(actors, OUT / "menus.json", anchor="ID")
    matched(actors, OUT / "menus-v8.json")
    (OUT / "evaluated").write_text("ok\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "fit.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT / "evaluated").exists():
            start = monotonic()
            try:
                execute()
            except Exception as e:
                status("error", error=str(e))
                raise
            status("complete", seconds=monotonic() - start)
