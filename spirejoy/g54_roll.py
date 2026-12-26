"""Same-state restarts. All learning inputs and returns come from self-play."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import encode
from g53_play import settings
from g53_screen import execute
from g54_prefix import BASE, START, TRAIN, load, receipt, source
from g54_runner import BIN
from v8_collect import digest


def lock():
    return {
        "base": source(),
        "data": digest(BASE / "roots.jsonl"),
        "code": digest(Path(__file__)),
        "runner": digest(BIN),
        "build": digest(Path("g54_runner.py")),
    }


def run(h, s, plan=(), **flags):
    c, e = settings("team", h, s, False)
    c[0] = BIN
    e.update(SPIRE_TRAIL54="1", SPIRE_SCHEDULE54=encode(plan), **flags)
    return json.loads(execute(c, e).stdout)


def point(g, act):
    return next((idx for idx, a, *_ in g["gates54"] if a == act), None)


def match(g, alt, idx):
    if (
        len(g["trace54"]) < idx
        or len(alt["trace54"]) < idx
        or g["trace54"][:idx] != alt["trace54"][:idx]
        or g["trace54"][idx][::2] != alt["trace54"][idx][::2]
        or [x for x in g["gates54"] if x[0] <= idx]
        != [x for x in alt["gates54"] if x[0] <= idx]
        or [x for x in g["picks"] if x[-1] < idx]
        != [x for x in alt["picks"] if x[-1] < idx]
    ):
        raise ValueError("prefix changed")


def prefix(row):
    h, s, *rec = row
    g = run(h, s)
    if receipt(g) != rec:
        raise ValueError("different factual")
    return g


def record(g):
    return [
        *receipt(g),
        point(g, 3),
        [x[0] for x in g["gates54"] if x[1] == 3 and x[-1] == "boss"],
    ]


def stage2(row):
    h, s, *_ = row
    g = prefix(row)
    ix = point(g, 2)
    if ix is None:
        return [h, s, None, []]
    output = []
    for stream in [0, 1]:
        for weight in [0, 50]:
            if stream == weight == 0:
                next_g = g
            else:
                options = {"SPIRE_CHECK51": "1"} if s % 41 == 1 else {}
                next_g = run(h, s, [[ix, stream, weight]], **options)
                match(g, next_g, ix)
            output.append([stream, weight, record(next_g)])
    return [h, s, ix, output]


def bank():
    return [r for r in load() if r[2] >= 1 and not r[6]]


def read():
    data = json.loads((BASE / "seconds.json").read_text())
    if data["source"] != lock() or [t[:2] for t in data["data"]] != [
        r[:2] for r in bank()
    ]:
        raise ValueError("unmatched data")
    return data["data"]


def main(n):
    src = lock()
    data = []
    with ProcessPoolExecutor(n) as pool:
        for row in pool.map(stage2, bank()):
            data.append(row)
            if len(data) % 64 == 0:
                print(
                    len(data),
                    [
                        (
                            w,
                            sum(
                                x[0] == 2
                                for h, s, ix, t in data
                                for r, z, x in t
                                if z == w
                            ),
                            sum(
                                x[1] for h, s, ix, t in data for r, z, x in t if z == w
                            ),
                        )
                        for w in [0, 50]
                    ],
                    flush=True,
                )
    if src != lock():
        raise ValueError("changed")
    print("done", len(data), sum(s < START + TRAIN for _, s, *_ in data))
    (BASE / "seconds.json").write_text(encode({"source": src, "data": data}))


if __name__ == "__main__":
    main(int(sys.argv[1]))
