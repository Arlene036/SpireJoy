"""Observe each acquired reward name from its first pick onward. Never used in training."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import STREAM, encode
from g28_build import BUILD, TARGET
from g29_eval import POLICIES, lock, read
from joyrm.scratch27 import evaluate
from v8_collect import digest
from v9_score import raw

BIN = BUILD / "target/release/examples/usage29"


def build():
    source = TARGET.read_text()
    for a, b in [
        (
            "let mut picks = vec![];",
            "let mut picks = vec![]; let mut completed = vec![];",
        ),
        ('"picks":picks,', '"picks":picks,"completed":completed,'),
        (
            "picks.push(json!([d.act,",
            """assert!(path.history.current.is_none());
            completed.push(path.history.fights.len());
            picks.push(json!([d.act,""",
        ),
    ]:
        if source.count(a) != 1:
            raise ValueError("unverified source")
        source = source.replace(a, b)
    path = TARGET.with_name("usage29.rs")
    path.write_text(source)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "usage29",
            "--locked",
            "--release",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


@cache
def vocab():
    return load_vocab()


def name(v):
    return v.removesuffix("_CARD")


def audit(b):
    obs = defaultdict(set)
    active = raw(b, 8, True)
    events = b["events"]
    seen = set()
    for _, (_, _, _, e) in events:
        if e[0] in ("draw", "play", "discard", "burn"):
            row = obs[name(e[2])]
            row.add(e[0])
            if e[0] == "play":
                if e[1] in seen:
                    row.add("repeat")
                seen.add(e[1])
                if e[3]:
                    row.add("auto")
    reachable = {node for _, node, _ in active["ledger"]}
    for child in sorted(active["nodes"], reverse=True):
        if child not in reachable:
            continue
        key = name(events[child][1][3][2])
        obs[key].add("contributed")
        for parent in active["parents"][child]:
            reachable.add(parent)
            if active["nodes"][parent] != active["nodes"][child]:
                obs[key].add("transfer")
                obs[name(events[parent][1][3][2])].add("transfer")
    return obs


def extract(g):
    battles = [b for _, b in sorted(g["bosses"].items(), key=lambda pair: int(pair[0]))]
    first = {}
    for menu, n in zip(g["picks"], g["completed"], strict=True):
        k, u = menu[2][menu[3]]
        if not 0 <= n <= len(battles):
            raise ValueError("out of range")
        if k == 17:
            first.setdefault(name(vocab()[u][1]), n)
    result = {}
    suffix = [audit(b) for b in battles]
    for card, n in first.items():
        entry = {"picked"}
        if n < len(battles):
            entry.add("later_fight")
        for row in suffix[n:]:
            entry.update(row.get(card, ()))
        result[card] = entry
    return result


def probe(job):
    key, r = job
    folder = POLICIES[key]
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(folder / "edges.json"),
        SPIRE_STREAM=str(STREAM),
    )
    env.pop("SPIRE_COMBAT_PANEL", None)
    command = [
        BIN,
        folder / "build.e2ew",
        folder / "combat.e2ew",
        r["hero"],
        str(r["opening"]),
        "cal",
        "-",
    ]
    g = json.loads(subprocess.check_output(command, env=env, timeout=120))
    if (
        g["picks"] != r["picks"]
        or g["floor"] != r["floor"]
        or any(r[k] != v for k, v in evaluate(g).items())
    ):
        raise ValueError("unmatched rollout")
    return extract(g)


def main():
    result = {}
    vocab()
    with ThreadPoolExecutor(7) as pool:
        for key in ("delayed", "win", "immediate", "flat"):
            entry = {"lock": lock(key)}
            for h, rows in read(key).items():
                counts = defaultdict(Counter)
                for choices in pool.map(probe, [(key, r) for r in rows]):
                    for card, tags in choices.items():
                        counts[card].update(tags)
                entry[h] = counts
                print(key, h, len(counts), flush=True)
            result[key] = entry
    Path("results/graph29-usage.json").write_text(
        encode({"cells": result, "runner": digest(BIN)}) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        main()
