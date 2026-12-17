"""Recheck every frozen fork with fresh policy draws and unchanged environment RNG."""

import fcntl
import json
import shutil
from collections import Counter
from pathlib import Path
from time import monotonic

from v9_collect import ROLES, collect, digest, read, weights
from v91_collect import SOURCE, streams, verify

OUT = Path("runs/v918")
SIM = OUT / "build/release/examples/v9"
ROLLS = Path("runs/v913")
MODE = "tail4_confirm"
SALT = 0x73EE4B91C2DF08A6


def spec(key):
    folder = ROLLS / key
    config = folder / "train/config.json"
    content = json.loads(config.read_text())
    if (
        digest(config) != json.loads((folder / "collected.json").read_text())["config"]
        or content[:4]
        != [
            "tail4_all",
            digest(ROLLS / "build/release/examples/v9"),
            *map(digest, weights(SOURCE)),
        ]
        or key not in ("A", "B")
    ):
        raise ValueError("frozen rollout source mismatch")
    starts = content[4]
    menus = {(r, s): ids for r, s, ids in content[5]}
    if (
        len(starts) != 8
        or len(set(starts)) != 8
        or len(menus) != 16
        or set(menus) != {(r, s) for r in ROLES for s in starts}
    ):
        raise ValueError("invalid menu schedule")
    return starts, menus


def check_streams(role, seed, old, new):
    if old[0] != new[0]:
        raise ValueError("changed natural game")
    base = seed ^ (0x9ABA60F if role == "Silent" else 0x1EDC344)
    orig, trial = streams(base ^ 0x41ED7AC5), streams(base ^ SALT)
    old_ids, new_ids = set(), set()
    last = 0
    cursor = new[0]["end"]
    for a, b in zip(old[1:], new[1:], strict=True):
        if (
            a["fork"] != b["fork"]
            or b["suffix_law"] != "tail4"
            or b["explore"][:1] != [4]
            or b["explore"][1][0] != len(b["picks"])
        ):
            raise ValueError("changed fork or exploration law")
        if b["start"] != cursor or b["end"] - cursor != sum(b["counts"]):
            raise ValueError("lost action rows")
        cursor = b["end"]
        if b["fork"][3] == 0:
            old_ids.add(next(orig))
            last = next(trial)
            if last in new_ids:
                raise ValueError("repeated draw stream")
            new_ids.add(last)
        if b["action_stream"] != last:
            raise ValueError("wrong action stream")
    if old_ids.intersection(new_ids):
        raise ValueError("overlapping action streams")
    return old_ids, new_ids


def check_panel(key, starts, menus):
    where = OUT / key
    expected = [
        MODE,
        *map(digest, [SIM, *weights(SOURCE)]),
        list(starts),
        [[r, s, menus[r, s]] for s in starts for r in ROLES],
    ]
    if json.loads((where / "config.json").read_text()) != expected:
        raise ValueError("confirmation config mismatch")
    previous, used = set(), set()
    counts = Counter()
    for (r, s), roots in menus.items():
        p = where / f"{r}-{s}.gz"
        old = read(ROLLS / key / "train" / p.name)
        verify([(r, s, p)], {(r, s): old[0]}, menus)
        new = read(p)
        a, b = check_streams(r, s, old, new)
        previous.update(a)
        used.update(b)
        counts.update(
            parents=1,
            menus=len(roots),
            repeats=len(b),
            options=(len(new) - 1) // 4,
            continuations=len(new) - 1,
        )
    if previous.intersection(used) or len(used) != 4 * counts["menus"]:
        raise ValueError("streams not independent")
    return counts, previous, used


def gather():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if shutil.disk_usage(OUT).free < 8 * 1024**3:
            raise OSError("low disk space")
        previous, used = set(), set()
        total = Counter()
        for key in ("A", "B"):
            starts, menus = spec(key)
            start = monotonic()
            collect(
                OUT / key, weights(SOURCE), starts, MODE, 4, menus=menus, executable=SIM
            )
            counts, a, b = check_panel(key, starts, menus)
            total.update(counts)
            previous.update(a)
            used.update(b)
            print("verified", key, counts, monotonic() - start, flush=True)
        if (
            total
            != Counter(
                parents=32, menus=91, repeats=364, options=370, continuations=1480
            )
            or len(used) != 364
            or previous.intersection(used)
        ):
            raise ValueError("incomplete confirmation")
        marker = OUT / "collected.json"
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(total, indent=2) + "\n")
        tmp.replace(marker)


if __name__ == "__main__":
    gather()
