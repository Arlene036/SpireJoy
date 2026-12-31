"""Diagnostic only. Restore every Act 3 reward menu reached by prior scratch search."""

import sys
from pathlib import Path
from unittest.mock import patch

import g98_bank as storage
import g99_bank as menus
from g81_reach import BANK, OUT, read
from g99_play import BASE, TEST
from v8_collect import digest

FOLDER = BASE / "late"
INDEX = BASE / "late.jsonl"


def jobs():
    pairs = []
    for r in read():
        h, s, b = r["hero"], r["opening"], r["best"]
        if s in TEST:
            raise ValueError("reserved opening")
        for t, i in enumerate(menus.positions(b, 3)):
            pairs.append(("late", h, s, 3, t, b["actions"][:i]))
    return pairs


def lock():
    return menus.lock() | {
        "late": digest(OUT),
        "roots": digest(BANK),
        "study": digest(Path(__file__)),
    }


def path(job):
    return FOLDER / menus.path(job).name


def collect(job):
    with patch.object(menus, "FOLDER", FOLDER):
        return menus.collect(job)


def load(workers=0):
    with patch.multiple(
        storage,
        FOLDER=FOLDER,
        INDEX=INDEX,
        jobs=jobs,
        path=path,
        lock=lock,
        collect=collect,
    ):
        return storage.load(None if workers else "late", 3, workers)


if __name__ == "__main__":
    load(int(sys.argv[1]))
