"""Separate menu selection from policy change by rerunning the frozen pilot actor."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g89_collect as collector
from g26_eval import encode
from g65_panel import paired
from g110_bank import BASE
from g110_deep import read
from g110_plan import PLAN, consistency, inspect, lock, pilot, sampler
from v8_collect import digest

CACHE = BASE / "recheck.json"
RESULT = Path("results/graph110-recheck.json")


def checks(rows):
    paths = {r["opening"]: r["best"]["actions"] for r in rows}
    jobs = []
    for (h, j, act), (s, a, b, _, i, room) in inspect(rows).items():
        if i:
            for at in [a, b]:
                for rep in range(4):
                    stream = (
                        110800000
                        + rep
                        + 4 * (j + 24 * ((act - 2) * 2 + int(h == "Silent")))
                    )
                    jobs.append((h, s, j, act, room, at, paths[s][:at], stream))
    return jobs


def validate(menu, trials):
    if len(trials) != 4 or any(len(r) != len(menu[0]) for r in trials):
        raise ValueError("different action space")
    values = np.array([consistency(trials[i : i + 2]) for i in (0, 2)])
    if values.min() < 0:
        return None
    return (values > 0).mean(0)


def report(n):
    rows = read(False)
    jobs = checks(rows)
    sig = {"inputs": lock(), "pilot": digest(PLAN), "source": digest(Path(__file__))}
    if not CACHE.exists():
        with (
            patch.object(collector, "configured", sampler),
            ThreadPoolExecutor(n) as pool,
        ):
            raw = list(pool.map(pilot, jobs))
        CACHE.write_text(
            encode([sig, [[*j[:6], j[-1], r] for j, r in zip(jobs, raw, strict=True)]])
            + "\n"
        )
    src, rows2 = json.loads(CACHE.read_text())
    if src != sig or any(
        v[:-1] != [*job[:6], job[-1]] for job, v in zip(jobs, rows2, strict=True)
    ):
        raise ValueError("mismatched replays")
    groups = defaultdict(Counter)
    contrasts = defaultdict(list)
    cursor = 0
    for (h, j, act), (s, a, b, results, i, room) in inspect(rows).items():
        if not i:
            continue
        u = groups[h]
        u["groups"] += 1
        both = []
        for k, menu in [("local", results[0]), ("full", results[i])]:
            trials = [r[-1] for r in rows2[cursor : cursor + 4]]
            cursor += 4
            u[k + "_attempts"] += sum(map(len, trials))
            both.append(validate(menu, trials))
        if any(x is None for x in both):
            u["unknown"] += 1
            continue
        u["matched"] += 1
        for k, vals in zip(("local", "full"), both, strict=True):
            for t, x in zip(("win", "clear", "progress"), vals, strict=True):
                u[k + "_" + t] += int(x * 2)
        contrasts[h, s].append(both[1] - both[0])
    if cursor != len(jobs):
        raise ValueError("wrong grouping")
    x = np.array([np.mean(a, 0) for a in contrasts.values()])
    return {
        "signature": sig,
        "archive": digest(CACHE),
        "cells": groups,
        "openings": len(x),
        "differences": {
            t: paired(x[:, i]) for i, t in enumerate(("win", "clear", "progress"))
        },
    }


if __name__ == "__main__":
    record = report(int(sys.argv[1]))
    RESULT.write_text(encode(record) + "\n")
    print(record["cells"], record["differences"])
