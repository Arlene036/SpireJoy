"""Reclassify an old test split as train-only. Sample by encounter, never by card."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import g123_bank as bank
import g125_play as parent
from g53_screen import execute
from g55_bank import offset
from g126_collect import BASE as RUN
from g126_collect import TEST, entries
from v8_collect import digest

BASE = RUN / "draft"
LIMIT = 128
REPS = bank.REPS
FIELDS = bank.FIELDS


def source(part):
    if part != "train":
        raise ValueError(part)
    return {
        "parent": parent.stamp("joint"),
        "starts": digest(parent.file("joint")),
        "code": {
            f: digest(Path(f))
            for f in (
                "g126_bank.py",
                "g123_bank.py",
                "g118_bank.py",
                "g119_bank.py",
                "g120_bank.py",
            )
        },
    }


def load(part):
    if part != "train" or set(parent.TEST) & (
        set(TEST) | {t["opening"] for k in ("train", "hold") for t in entries(k)}
    ):
        raise ValueError("overlap")
    todo = []
    for h, rs in parent.read("joint").items():
        keep = [r for r in rs if any(a == 2 for a, *_ in r["picks"]) and not r["cap"]]
        if len(keep) < LIMIT:
            raise ValueError("not enough entries")
        todo.extend(
            {"hero": h, "opening": r["opening"], "picks": r["picks"]}
            for r in keep[:LIMIT]
        )
    return todo


def collect(job):
    part, t = job
    dst = BASE / part / f"{t['hero']}-{t['opening']}-10.npz"
    if dst.exists():
        return [digest(dst)]
    c, e = parent.settings("joint", t["hero"], t["opening"], False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if g["picks"] != t["picks"] or g["practice"] or g["restart62"] or g["retry"]:
        raise ValueError("different path")
    valid = []
    for a, _, opts, _, j in g["picks"]:
        idx = offset(g, j, False)
        if (
            a == 2
            and len(opts) > 1
            and str(idx) in g["bosses"]
            and g["bosses"][str(idx)]["act"] == 2
        ):
            valid.append((j, idx))
    if not valid:
        return ["none"]
    j, idx = valid[t["opening"] % len(valid)]
    return [bank.sweep(c, e, g, 10, j, idx, dst)]


def scope():
    return patch.multiple(bank, BASE=BASE, source=source, load=load, collect=collect)


def rows():
    with scope():
        yield from bank.rows("train")


if __name__ == "__main__":
    with scope():
        bank.main("train", int(sys.argv[1]))
