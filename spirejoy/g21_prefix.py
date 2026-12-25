"""Locate the first observed disagreement between the two refreshed policies.

The two sampling passes share seeds and action uniform variates. Require identical
recorded state and action encoding, including the ordered deck used for lookups.
Once a policy makes a different decision, never compare subsequent choices as
if the states were still paired.
"""

import gzip
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g17_data import route
from g21_build import BUILD, SOURCE
from g21_collect import ARMS, FRESH, OUT, ROLES, ROOT, actor_files, digest, pin, write
from g21_data import validate
from v9_data import decode

NAMES = ("draft", "build", "combat")


def equal_state(left, right):
    return left.keys() == right.keys() and all(
        np.array_equal(left[k], right[k]) for k in left if k not in ("logits", "a")
    )


CACHE = OUT / "prefix"
BINARY = BUILD / "target/release/examples/prefix21"
TRACE = SOURCE.with_name("prefix21.rs")


def build():
    source = SOURCE.read_text()
    old = "if natural { [128usize; 2] }"
    if source.count(old) != 1:
        raise ValueError("wrong logger")
    # Change the output reservoir only, after the trajectory has finished.
    TRACE.write_text(source.replace(old, "if natural { [1_000_000usize; 2] }"))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--example",
            "prefix21",
            "-j",
            "1",
        ],
        cwd=BUILD,
        check=True,
    )


def complete(k, h, seed, files):
    key = f"{h}-{seed}"
    cache = CACHE / f"{k}-{key}.json"
    path = OUT / k / (key + ".gz")
    if [digest(path.with_suffix(s)) for s in (".gz", ".bin")] != files[:2]:
        raise ValueError("input drift")
    with gzip.open(path) as f:
        logged = json.loads(f.readline())
    name = ARMS[k][0]
    a, c, d = actor_files(ROOT / name)
    td = CACHE
    with TemporaryDirectory(dir=td) as folder:
        trace = Path(folder) / "moves"
        raw = subprocess.check_output(
            [BINARY, a, c, h, str(seed), "trace-cal", trace, "--draft", d],
            env=dict(
                os.environ,
                SPIRE_ROOTS="[]",
                SPIRE_RELATION=str(ROOT / name / "relation.json"),
                VECLIB_MAXIMUM_THREADS="1",
            ),
        )
        if json.loads(raw) != logged:
            raise ValueError("failed natural replay")
        stored = {r["index"]: r for r in decode(path.with_suffix(".bin"))}
        # Verify every originally recorded state, score and selected index.
        total = 0
        for r in decode(trace):
            i = r["index"]
            if i != total:
                raise ValueError("missing action")
            total += 1
            if i in stored:
                old = stored.pop(i)
                if any(not np.array_equal(old[j], r[j]) for j in r if j != "sample"):
                    raise ValueError("changed record")
        if stored or total != logged["end"]:
            raise ValueError("missing records")
        pin(cache, {"original": files[:2], "digest": digest(trace), "rows": total})
        return trace.read_bytes()


def source(k, key, files, stream):
    path = OUT / k / (key + ".gz")
    if [digest(path.with_suffix(s)) for s in (".gz", ".bin")] != files[:2]:
        raise ValueError("changed trajectory")
    with gzip.open(path) as f:
        g = json.loads(f.readline())
    graph = {}
    for p, q in zip(g["picks"], g["kg"], strict=True):
        if p[-1] != q[0]:
            raise ValueError("menu drift")
        graph[q[0]] = (p[:3], q[1], q[4])
    return decode(stream), graph


def compare(sources):
    (a, x), (b, y) = sources
    steps = Counter()
    for r, t in zip_longest(a, b):
        if r is None or t is None or not equal_state(r, t):
            return "incomplete", steps
        i = r["index"]
        if x.get(i) != y.get(i):
            return "context", steps
        if r["n_classes"] < 2:
            continue
        kind = NAMES[route(r)]
        steps[kind] += 1
        steps["greedy_change_" + kind] += int(
            np.argmax(r["logits"]) != np.argmax(t["logits"])
        )
        if r["a"] != t["a"]:
            return kind, steps
    return "same", steps


def main():
    info = {}
    result = {}
    for k in ("fresh", "winfresh"):
        validate(k)
        src = OUT / k / "labels.json"
        info[k] = json.loads(src.read_text())
        result[k] = digest(src)
    build()
    CACHE.mkdir(exist_ok=True)
    result["logger"] = {"source": digest(TRACE), "original": digest(SOURCE)}
    pin(CACHE / "run.json", result)
    for h in ROLES:

        def trial(seed, h=h, info=info):
            key = f"{h}-{seed}"
            path = CACHE / (key + ".json")
            if path.exists():
                return json.loads(path.read_text())
            with TemporaryDirectory(dir=CACHE) as td:
                rows = []
                for k, v in info.items():
                    stream = Path(td) / k
                    stream.write_bytes(complete(k, h, seed, v[key]["files"]))
                    rows.append(source(k, key, v[key]["files"], stream))
                first, events = compare(rows)
            if first in ("incomplete", "context"):
                raise ValueError("divergent state before action")
            record = {"key": key, "first": first, "events": dict(events)}
            pin(path, record)
            return record

        with ThreadPoolExecutor(2) as executor:
            records = list(executor.map(trial, FRESH))
        counts, steps = Counter(), Counter()
        for record in records:
            key, first, events = record["key"], record["first"], record["events"]
            counts[first] += 1
            steps.update(events)
            if (
                first == "same"
                and info["fresh"][key]["natural"] != info["winfresh"][key]["natural"]
            ):
                raise ValueError("unexplained outcome")
        result[h] = {"first": dict(counts), "common_prefix": dict(steps)}
        print(h, counts, steps, flush=True)
    write(Path("results/graph21-prefix.json"), result)


if __name__ == "__main__":
    main()
