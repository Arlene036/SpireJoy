"""Screen all legal actions at train-only Act 2 restarts. Keep only state selection."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import encode, identity
from g53_screen import execute
from g55_bank import offset
from g76_play import configured
from g81_reach import read
from g97_play import PARENT
from g98_play import route
from g101_runner import BIN
from g102_play import configure
from g102_schedule import decisions
from v8_collect import digest

BASE = Path("runs/g104")
INDEX = BASE / "screen.jsonl"
PRACTICE = PARENT / "step128"
TEST = [s + i for s in (256100000, 256300000, 256500000, 256700000) for i in range(250)]


def candidates():
    for row in read():
        h, s, p = row["hero"], row["opening"], row["best"]
        if s in TEST:
            raise ValueError("overlap")
        for room in ("elite", "boss"):
            ids = decisions(p, 2, room)
            if ids:
                for at in sorted({ids[0], ids[len(ids) // 2]}):
                    yield h, s, room, at, p["actions"][:at]


def spec():
    return {
        "source": digest(Path(__file__)),
        "practice": identity(PRACTICE),
        "runner": digest(BIN),
        "plan": digest(Path("GRAPH104_PLAN.md")),
    }


def sweep(job):
    i, (h, s, room, at, cut) = job
    c, e = configured(PRACTICE, h, s, 104300000 + i, "block", "unit", True, False)
    configure(c, e, "long")
    route(e, "fixed")
    e.update(
        SPIRE_PREFIX62=encode(cut),
        SPIRE_TRAIL54="1",
        SPIRE_REPS53="2",
        SPIRE_FORK53="1,2",
    )
    with TemporaryDirectory(dir=BASE) as tmp:
        c[5:7] = ["sweep", Path(tmp) / "row.bin", str(at)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    n = g["trace54"][at][2]
    if (
        g["trace54"][:at] != cut
        or g["restart62"] != at
        or n < 2
        or [x["fork"] for x in arms]
        != [[at, 2, j, a, n] for j in range(2) for a in range(n)]
    ):
        raise ValueError("invalid intervention")
    idx = str(offset(g, at, True))
    if any(
        x["bosses"][idx]["room"] != room or x["practice"] or x["retry"] for x in arms
    ):
        raise ValueError("different battle")
    y = [int(x["bosses"][idx]["cleared"]) for x in arms]
    pair = [a + b for a, b in zip(y[:n], y[n:], strict=True)]
    return [
        h,
        s,
        room,
        at,
        n,
        sum(len(set(v)) == 2 for v in [y[:n], y[n:]]),
        max(pair) - min(pair),
        sum(y),
        sum("cap" in a for a in arms),
    ]


def records():
    header, *entries = map(json.loads, INDEX.read_text().splitlines())
    if header != spec():
        raise ValueError("changed screen")
    for x, y in zip(candidates(), entries, strict=True):
        if list(x[:4]) != y[:4]:
            raise ValueError("changed histories")
    return entries


def prepare(workers):
    path = INDEX.with_suffix(".partial")
    if INDEX.exists():
        return records()
    jobs = list(enumerate(candidates()))
    done = 0
    if path.exists():
        header, *prior = map(json.loads, path.read_text().splitlines())
        if header != spec() or any(
            v[:4] != list(jobs[i][1][:4]) for i, v in enumerate(prior)
        ):
            raise ValueError("mismatched paths")
        done = len(prior)
    with ThreadPoolExecutor(workers) as pool, path.open("a") as f:
        if not f.tell():
            print(encode(spec()), file=f, flush=True)
        for i, row in enumerate(pool.map(sweep, jobs[done:]), done + 1):
            print(encode(row), file=f, flush=True)
            if i % 20 == 0:
                print(i, len(jobs), flush=True)
    path.replace(INDEX)
    return records()


if __name__ == "__main__":
    print(len(prepare(int(sys.argv[1]))))
