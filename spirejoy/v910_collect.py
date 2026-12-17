"""Collect the second precommitted training block with the same V9.9 actor."""

import fcntl
import json
import shutil
from pathlib import Path
from time import monotonic

from v9_collect import CAL, PANEL, ROLES, TEST, collect, digest, read, weights
from v91_collect import SOURCE, history, verify
from v91_collect import STARTS as ARCHIVE
from v93_context import OUT as CENSUS
from v93_context import STARTS
from v93_run import BLOCK
from v93_schedule import contexts, plan
from v95_repeat import NEW
from v97_collect import OUT as FIRST
from v97_collect import SIM

OUT = Path("runs/v910")
SECOND = STARTS[8:16]


def schedule():
    if len(SECOND) != len(BLOCK) or any(
        set(SECOND).intersection(s) for s in (BLOCK, ARCHIVE, PANEL, NEW, CAL, TEST)
    ):
        raise ValueError("invalid training split")
    cfg = json.loads((CENSUS / "census/config.json").read_text())
    hashes = list(map(digest, weights(SOURCE)))
    if cfg[0] != "train" or cfg[2:5] != [*hashes, list(STARTS)]:
        raise ValueError("unexpected census source")
    first = json.loads((FIRST / "train/config.json").read_text())
    if first[:5] != ["explore4_all", digest(SIM), *hashes, list(BLOCK)]:
        raise ValueError("collector or source policy changed")
    tasks = [(r, s, CENSUS / "census" / f"{r}-{s}.gz") for s in SECOND for r in ROLES]
    records = {(r, s): read(p)[0] for r, s, p in tasks}
    public = contexts(tasks, json.loads((CENSUS / "profiles.json").read_text()))
    menus, stats = plan(records, public, history(), SECOND)
    frozen = json.loads((CENSUS / "schedule.json").read_text())[1]
    if (
        menus != {(r, s): idx for r, s, idx in frozen}
        or stats != json.loads((CENSUS / "coverage.json").read_text())[1]
    ):
        raise ValueError("different intervention schedule")
    return records, menus


def gather():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "collect.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = monotonic()
        if shutil.disk_usage(OUT).free < 20 * 1024**3:
            raise OSError("insufficient space")
        records, menus = schedule()
        sizes = [
            len(opts)
            for key, g in records.items()
            for _, _, opts, _, i in g["picks"]
            if i in menus[key]
        ]
        print(
            "block B",
            len(records),
            "menus",
            len(sizes),
            "options",
            sum(sizes),
            "branches",
            4 * sum(sizes),
            flush=True,
        )
        tasks = collect(
            OUT / "train",
            weights(SOURCE),
            SECOND,
            "explore4_all",
            4,
            menus=menus,
            executable=SIM,
        )
        verify(tasks, records, menus)
        report = {
            "parents": len(records),
            "menus": len(sizes),
            "options": sum(sizes),
            "branches": 4 * sum(sizes),
            "config": digest(OUT / "train/config.json"),
        }
        path = OUT / "collected.json"
        if path.exists():
            if not report.items() <= json.loads(path.read_text()).items():
                raise ValueError("inconsistent completed collection")
        else:
            report["seconds"] = monotonic() - started
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(path)
        print(report, flush=True)
        return tasks


if __name__ == "__main__":
    gather()
