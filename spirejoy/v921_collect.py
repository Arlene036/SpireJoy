"""Collect the two reserved training blocks without changing the behavior law."""

import fcntl
import json
import shutil
from collections import Counter
from pathlib import Path
from time import monotonic

from v9_collect import CAL, PANEL, ROLES, TEST, collect, digest, read, weights
from v91_collect import SOURCE, history, verify
from v91_collect import STARTS as ARCHIVE
from v93_context import OUT as CENSUS
from v93_context import STARTS
from v93_schedule import contexts, plan
from v95_repeat import NEW
from v910_collect import BLOCK, SECOND
from v913_collect import MODE, SIM, replay
from v913_collect import OUT as ORIGINAL

OUT = Path("runs/v921")
FRESH = {"C": STARTS[16:24], "D": STARTS[24:32]}


def split():
    blocks = [BLOCK, SECOND, *FRESH.values()]
    if (
        any(len(block) != 8 for block in blocks)
        or [s for block in blocks for s in block] != list(STARTS)
        or len(set(STARTS)) != 32
        or any(set(STARTS).intersection(s) for s in (ARCHIVE, CAL, PANEL, TEST, NEW))
    ):
        raise ValueError("overlapping or incomplete training panels")


def schedule(key):
    split()
    block = FRESH[key]
    actors = list(map(digest, weights(SOURCE)))
    for label in "AB":
        cfg = json.loads((ORIGINAL / label / "train/config.json").read_text())
        if cfg[:4] != [MODE, digest(SIM), *actors]:
            raise ValueError("changed collector or source")
    cfg = json.loads((CENSUS / "census/config.json").read_text())
    if cfg[0] != "train" or cfg[2:5] != [*actors, list(STARTS)]:
        raise ValueError("changed census")
    tasks = [(r, s, CENSUS / "census" / f"{r}-{s}.gz") for s in block for r in ROLES]
    records = {(r, s): read(p)[0] for r, s, p in tasks}
    public = contexts(tasks, json.loads((CENSUS / "profiles.json").read_text()))
    menus, stats = plan(records, public, history(), block)
    idx = "ABCD".index(key)
    if [[r, s, menus[r, s]] for s in block for r in ROLES] != json.loads(
        (CENSUS / "schedule.json").read_text()
    )[idx] or stats != json.loads((CENSUS / "coverage.json").read_text())[idx]:
        raise ValueError("changed menu schedule")
    return records, menus


def coverage(tasks, records, menus):
    if len(tasks) != len(records) or {(r, s) for r, s, _ in tasks} != set(records):
        raise ValueError("incomplete collection")
    verify(tasks, records, menus)
    stats = {r: Counter() for r in ROLES}
    for r, s, path in tasks:
        games = read(path)
        d = stats[r]
        d["parents"] += 1
        d["menus"] += len(menus[r, s])
        for game in games[1:]:
            n, rare = game["explore"][1]
            d.update(suffixes=1, decisions=n, rare_actions=rare)
        d.update(replay(path, r, s, games, tail=True))
        if d["decisions"] != d["checked"]:
            raise ValueError("missing autonomous draws")
    return stats


def gather():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key, block in FRESH.items():
            if shutil.disk_usage(OUT).free < 20 * 1024**3:
                raise OSError("low disk")
            folder = OUT / key
            start = monotonic()
            records, menus = schedule(key)
            sizes = [
                len(options)
                for k, g in records.items()
                for _, _, options, _, i in g["picks"]
                if i in menus[k]
            ]
            print(
                "block",
                key,
                "parents",
                len(records),
                "menus",
                len(sizes),
                "options",
                sum(sizes),
                "continuations",
                4 * sum(sizes),
                flush=True,
            )
            tasks = collect(
                folder / "train",
                weights(SOURCE),
                block,
                MODE,
                4,
                menus=menus,
                executable=SIM,
            )
            stats = coverage(tasks, records, menus)
            marker = folder / "collected.json"
            info = {"config": digest(folder / "train/config.json"), "coverage": stats}
            if marker.exists():
                if not info.items() <= json.loads(marker.read_text()).items():
                    raise ValueError("changed frozen panel")
            else:
                info["seconds"] = monotonic() - start
                tmp = marker.with_suffix(".tmp")
                tmp.write_text(json.dumps(info, indent=2) + "\n")
                tmp.replace(marker)
            print("verified", key, info, flush=True)


if __name__ == "__main__":
    gather()
