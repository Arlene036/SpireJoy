"""Confirmation on fresh starts for a combat comparison loss chosen after the main study."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from effect_rules import load_vocab
from g26_eval import HEROES, STREAM, encode, identity
from g28_eval import contrast
from g30_eval import METRICS, POLICIES, lock, replay
from g30_follow import check
from g30_rollout import OUT, PRE, STEPS, collect, phase
from g30_signal import inspect
from g30_summary import cell
from v8_collect import digest

CASES = [*range(120503000, 120503500), *range(120701000, 120701500)]
OFF = CASES[:64] + CASES[500:564]
CHECK = range(120030000, 120030256)
LABELS = ("win", "settled", "rank")


def header(k):
    return {
        "evaluation": lock(k),
        "procedure": digest(Path("g30_pair_eval.py")),
        "plan": digest(Path("GRAPH30_PAIR_PLAN.md")),
    }


def tasks(k):
    return [(k, h, s) for s in (OFF if k.endswith("-off") else CASES) for h in HEROES]


def read(k):
    with (OUT / f"confirm-{k}.jsonl").open() as f:
        meta = json.loads(next(f))
        rows = list(map(json.loads, f))
    if meta != header(k) or [(k, r["hero"], r["opening"]) for r in rows] != tasks(k):
        raise ValueError("changed confirmatory data")
    return {h: [r for r in rows if r["hero"] == h] for h in HEROES}


def evaluate(k):
    for key in (k, k + "-off"):
        path = OUT / f"confirm-{key}.jsonl"
        if path.exists():
            read(key)
            continue
        tmp = path.with_suffix(".tmp")
        with ThreadPoolExecutor(5) as pool, tmp.open("x") as f:
            print(encode(header(key)), file=f)
            for i, row in enumerate(pool.map(replay, tasks(key)), 1):
                print(encode(row), file=f)
                if i % 500 == 0:
                    print(key, i, flush=True)
        tmp.replace(path)
        read(key)


def signals(job):
    root, k, h, s = job
    _, rows = collect(POLICIES[k], h, s, STREAM, root / f"{h}-{s}", arm="settled")
    return [inspect(r) for r in rows if "tactics" in r]


def report():
    from g30_pair import hashes

    entry = json.loads((OUT / "rank" / "protocol.json").read_text())
    if entry != {
        "steps": STEPS,
        "initial": identity(PRE),
        "arm": "rank",
        "source": hashes(),
    }:
        raise ValueError("inconsistent protocol")
    hist = list(
        map(json.loads, (OUT / "rank" / "history.jsonl").read_text().splitlines())
    )
    if len(hist) != STEPS or json.loads(
        (OUT / "rank" / "complete.json").read_text()
    ) != identity(POLICIES["rank"]):
        raise ValueError("missing endpoint")
    for i, r in enumerate(hist):
        if (
            r["maxerr"] > 5e-4
            or r["step"] != i + 1
            or r["phase"] != phase("settled", i)
        ):
            raise ValueError("bad update")
        if i % 16 == 0 and r["start"] != identity(
            OUT / "rank" / f"step{i}" if i else PRE
        ):
            raise ValueError("bad checkpoint")
    rows = {k: read(k) for k in LABELS}
    vocab = load_vocab()
    result = {
        "history": hist,
        "cells": {},
        "graph": {},
        "paired": {},
        "locks": {},
        "signal": {},
        "follow": {},
    }
    for k in LABELS:
        result["locks"][k] = header(k)
        off = read(k + "-off")
        result["cells"][k] = {h: cell(rows[k][h], vocab) for h in HEROES}
        result["graph"][k] = {
            h: contrast([r for r in rows[k][h] if r["opening"] in OFF], off[h], METRICS)
            for h in HEROES
        }
        c = Counter()
        for r in rows[k]["Silent"]:
            if r["review"].get("wave_installs"):
                c.update(check(k, r["opening"], r)[0])
        result["follow"][k] = dict(c)
    for a, b in (("rank", "settled"), ("rank", "win"), ("settled", "win")):
        result["paired"][a + "-" + b] = {
            h: contrast(rows[a][h], rows[b][h], METRICS) for h in HEROES
        }
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as pool:
        for k in ("rank", "settled"):
            result["signal"][k] = {}
            for h in HEROES:
                totals = Counter()
                samples = []
                for group in pool.map(signals, [(Path(tmp), k, h, s) for s in CHECK]):
                    for counts, diff in group:
                        totals.update(counts)
                        if diff:
                            samples.append(diff)
                result["signal"][k][h] = dict(
                    totals, medians=[median(z) for z in zip(*samples, strict=True)]
                )
                print(k, h, totals, flush=True)
    Path("results/graph30-pair.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    POLICIES["rank"] = OUT / "rank" / f"step{STEPS}"
    for arm in sys.argv[1:]:
        if arm == "report":
            report()
        elif arm in LABELS:
            evaluate(arm)
        else:
            raise ValueError("unknown arm")
