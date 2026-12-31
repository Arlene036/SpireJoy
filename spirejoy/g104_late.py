"""Re-evaluate Act 3 training offers under a common final policy per cell and new streams."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import g103_late as old
from g26_eval import encode
from g102_schedule import schedule
from g104_play import BASE, CELLS, TEST, home, settings, stamp
from v8_collect import digest


def study(n):
    tasks = [x for b in schedule("full")[104:] for x in b if x[2] == "late"]
    expected = [(h, s, len(cut)) for h, s, _, cut, _ in tasks]

    def keys(data):
        return [(m["hero"], m["opening"], m["at"]) for m in data]

    out = {
        "source": digest(Path(__file__)),
        "reader": digest(Path("g103_late.py")),
        "actors": {},
    }
    with (
        patch.multiple(old, settings=settings, BASE=BASE, TEST=TEST),
        ThreadPoolExecutor(n) as pool,
    ):
        for k in CELLS:
            journal = home(k) / "train.jsonl"
            log = list(map(json.loads, journal.read_text().splitlines()))
            orig = [
                m for batch in log for m in batch["outcomes"] if m["phase"] == "late"
            ]
            fresh = list(
                pool.map(old.retry, [(k, i + 800000, j) for i, j in enumerate(tasks)])
            )
            if any(keys(x) != expected for x in (orig, fresh)):
                raise ValueError("unmatched histories")
            flags = {m["opening"] for m in orig if any(y[0] for y in m["values"])}
            out["actors"][k] = {
                "actor": stamp(k),
                "log": digest(journal),
                "training": old.summarize(orig),
                "retest": old.summarize(fresh),
                "elsewhere": sum(
                    y[0]
                    for m in fresh
                    if m["opening"] not in flags
                    for y in m["values"]
                ),
            }
            print(k, len(flags), flush=True)
    Path("results/graph104-late.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    study(int(sys.argv[1]))
