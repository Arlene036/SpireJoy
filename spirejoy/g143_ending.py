"""Replay held decision prefixes with hidden-order checks. Save no training targets."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import g140_bank as bank
import g143_play as play
from g26_eval import encode
from g53_screen import execute
from g128_data import thaw
from g142_case import state_id
from v8_collect import digest
from v9_data import decode

OUT = play.BASE / "ending.json"


def revise(scores, ends):
    values = np.array(scores, dtype=int)
    y = np.array(ends, dtype=int)
    if (
        values.shape != y.shape
        or values.ndim != 2
        or values.shape[0] != 3
        or not np.isin(y, [-2, -1, 0, 1]).all()
    ):
        raise ValueError("invalid probe")
    updated = values + 72 * y
    return np.where(
        (y == -2).any(1, keepdims=True),
        values,
        (updated - updated.max(1, keepdims=True)).clip(-108, 0),
    )


def one(job):
    part, h, s, act, sha = job
    menus = [m for m in bank.read(bank.path(job))["menus"] if m["role"] != "draft"]
    if not menus:
        return []
    c, e = bank.prev.settings("guard", h, s, False)
    stream = str(bank.census.STREAM if sha else bank.STREAM)
    e.update(SPIRE_STREAM=stream, SPIRE_TRAIL54="1")
    if sha:
        p = bank.census.path((part, h, s))
        if digest(p) != sha:
            raise ValueError("modified episode")
        g = bank.read(p)["game"]
    else:
        g = json.loads(execute(c, e).stdout)
    out = []
    for m in menus:
        j = m["index"]
        prefix = g["trace54"][:j]
        c, e = play.settings("search", h, s, False)
        e.update(
            SPIRE_STREAM=stream,
            SPIRE_PREFIX62=encode(prefix),
            SPIRE_TRAIL54="1",
            SPIRE_CHECK51="1",
        )
        with TemporaryDirectory() as root:
            dst = Path(root) / "state"
            c[5:7] = ["trace-cal", dst]
            r = json.loads(execute(c, e).stdout)
            row = next(x for x in decode(dst) if x["index"] == j)
        old = next(x for x in g["probes51"] if x[0] == j)
        probe = next(x for x in r["probes51"] if x[0] == j)
        scores, ends = probe[6]
        if (
            r["trace54"][:j] != prefix
            or r["restart62"] != j
            or state_id(row) != state_id(thaw(m["row"]))
        ):
            raise ValueError(("prefix mismatch", job, j))
        if old[5] != scores or not np.array_equal(revise(scores, ends), probe[5]):
            raise ValueError(("score mismatch", job, j, old[5], scores))
        out.append([[h, s, act, j], scores, ends, probe[5]])
    return out


def main(workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for batch in pool.map(one, bank.jobs("hold")) for r in batch]
    print("verified", len(rows))
    OUT.write_text(encode(rows) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
