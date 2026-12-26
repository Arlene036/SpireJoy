"""Keep card-name filters entirely downstream of training and model selection."""

import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import encode
from g54_choices import REPS, compare
from g54_usage import REPORT, inspect
from g55_eval import file, read, settings
from g55_suite import ARMS
from v8_collect import digest


def usage(job):
    return inspect(*job, configure=settings)


def review(n):
    vocab = load_vocab()
    ids = {
        k: [
            i
            for i, (t, v) in vocab.items()
            if t == "card" and v.removesuffix("_CARD") == k
        ]
        for k in REPORT
    }
    out = {}
    keys = ["team", "rplan", "pplan", "full", "oplan"]
    with ProcessPoolExecutor(n) as pool:
        for k in keys:
            if not ARMS[k].planner:
                raise ValueError("wrong intervention")
            todo = []
            for h, rs in read(k).items():
                for r in rs:
                    names = {
                        key: v
                        for key, v in ids.items()
                        if "picked" in r["usage"].get(key, [])
                    }
                    if names:
                        todo.append((k, h, r, names))
            tally = {name: Counter() for name in REPORT}
            for rec in pool.map(usage, todo):
                for name, x in rec.items():
                    tally[name].update(x)
            out[k] = {"records": digest(file(k)), "counts": tally}
            print(k, len(todo), flush=True)
            if k == "full":
                cases = [
                    (h, r, name, v)
                    for _, h, r, names in todo
                    for name, v in names.items()
                ]
                rows = list(pool.map(partial(compare, configure=settings), cases))
                receipt = {
                    "rows": rows,
                    "reps": REPS,
                    "source": digest(file(k)),
                    "fields": ["fight", "acts", "win", "J", "floor"],
                }
                Path("results/graph55-choices.json").write_text(encode(receipt) + "\n")
    Path("results/graph55-usage.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    review(int(sys.argv[1]))
