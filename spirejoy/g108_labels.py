"""Recover per-encounter training targets by exact replay of our own search archive."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import encode
from g53_screen import execute
from g106_bank import ARCHIVE, HOLD, manifest, schedule, teacher
from joyrm.settled30 import credit, window
from v8_collect import digest

BASE = Path("runs/g108")
LABELS = BASE / "targets.json"
VALID = BASE / "validation.json"
AXES = ("chain", "flow", "reuse")


def recover(args):
    job, meta = args
    c, e = teacher(*job)
    with TemporaryDirectory(dir=BASE) as folder:
        p = Path(folder) / "trace.bin"
        c[5:7] = ["trace-cal", p]
        g = json.loads(execute(c, e).stdout)
        if (
            digest(p) != meta["data"]
            or g["trace54"][: len(job[3])] != job[3]
            or g["end"] != meta["steps"]
        ):
            raise ValueError("different teacher replay")
    labels = {}
    for _, act, room, win, bid in meta["tags"]:
        if bid in labels:
            continue
        b = g["bosses"][str(bid)]
        if (act, room, win) != (b["act"], b["room"], int(b["cleared"])):
            raise ValueError("battle mismatch")
        if "cap" in g and bid == len(g["bosses"]) - 1:
            labels[bid] = None
            continue
        y = credit(b, limit=window(b, True))[0]
        labels[bid] = [win, *[y[k] for k in AXES]]
    return meta["stream"], labels


def header(valid):
    return {
        str(p): digest(Path(p))
        for p in (
            HOLD if valid else ARCHIVE,
            __file__,
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
            "v9_score.py",
        )
    }


def read(valid=False):
    d = json.loads((VALID if valid else LABELS).read_text())
    if d["source"] != header(valid):
        raise ValueError("label inputs changed")
    return {int(k): {int(i): v for i, v in vs.items()} for k, vs in d["labels"].items()}


def build(valid, n):
    rows = manifest(valid)
    todo = list(zip(schedule(valid), rows, strict=True))
    labels = {}
    with ThreadPoolExecutor(n) as pool:
        for i, (k, row) in enumerate(pool.map(recover, todo), 1):
            labels[k] = row
            if i % 100 == 0:
                print(i, len(todo), flush=True)
    if len(labels) != len(todo):
        raise ValueError("duplicate run")
    dest = VALID if valid else LABELS
    dest.write_text(encode({"source": header(valid), "labels": labels}))
    print(dest, len(labels), sum(map(len, labels.values())))


if __name__ == "__main__":
    build(sys.argv[1] == "valid", int(sys.argv[2]))
