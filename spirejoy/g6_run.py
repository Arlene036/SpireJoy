"""Simulate and independently recompute relation attention and action probabilities."""

import argparse
import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from g5_solo import prune
from g6_build import BIN
from kg_rank import rank
from kg_run import GRAPH, ROLES, TRAIN, digest, inputs, read, weights, write

OUT = Path("runs/g6")
INITIAL = [
    [[-0.5, 1.0, 0.25, 0.25], [-0.12, 0.60, 0.2, 0.1]],
    [[-0.5, 1.0, 0.25, 0.25], [0.0, 0.72, 0.33, 0.10]],
]
ARMS = {"light": (1, False), "strong": (2, False), "false": (2, True)}


@lru_cache
def graph():
    return prune(inputs())


def features(deck, name, g):
    """Read only present instances. Empty slots contribute exactly zero."""
    incoming, reverse = [], []
    sources = g["sources"]
    known = list(dict.fromkeys(c for c in deck if c in sources))
    for i, c in enumerate(known):
        age = 1 if not i else 0.95 if i + 1 == len(known) else 0.65
        n = deck.count(c)
        for group in sources[c]:
            if name in group:
                count = sum(t in group for t in deck)
                incoming.append([1.0, 1 / (1 + count), age, n / (2 + n)])
    counts = [sum(t in group for t in deck) for group in sources.get(name, []) if group]
    for n in counts:
        if n:
            reverse.append(
                [
                    1.0,
                    n / (n + 2),
                    np.count_nonzero(counts) / len(counts),
                    1 / (1 + deck.count(name)),
                ]
            )
    return incoming, reverse


def tokens(deck, offers, act, model):
    g = graph()
    valid = []
    rows = [([], []) for _ in offers]
    for i, (k, v) in enumerate(offers):
        name = g["targets"].get(str(v))
        if k == 17 and name:
            valid.append(i)
            rows[i] = features(deck, name, g)
    if model["rotate"] and valid:
        rows0 = rows.copy()
        for i, j in zip(valid, valid[1:] + valid[:1], strict=True):
            rows[i] = rows0[j]
    if act not in (1, 2, 3):
        raise ValueError("act")
    return rows, model["scale"] * (4 - act) * 2


def predict(pack, model):
    rows, scale = pack
    offsets = np.zeros(len(rows))
    for i, both in enumerate(rows):
        for x, w in zip(both, model["weights"], strict=True):
            if x:
                q, v = np.array(w) @ np.transpose(x)
                e = np.exp(q)
                offsets[i] += e @ v / (1.0 + e.sum())
    return (offsets * scale).astype(np.float32)


def audit(g, model, sample):
    menus = {}
    for (act, _, offers, c, idx), (i, deck, d, raw) in zip(
        g["picks"], g["kg"], strict=True
    ):
        pack = tokens(deck, offers, act, model)
        x = predict(pack, model)
        if idx != i or i in menus or not np.allclose(x, d, rtol=0, atol=2e-6):
            raise ValueError(("relation drift", i, x, d))
        z = rank(np.asarray(raw, np.float32), x, offers, sample)
        if not sample and (
            z.argmax() != c or offers[c][0] != offers[np.argmax(raw)][0]
        ):
            raise ValueError(("bad ranking", z, c))
        menus[i] = (pack, z, c)
    return menus


def spec(key):
    scale, rotate = ARMS[key]
    return {"weights": INITIAL, "scale": scale, "rotate": rotate}


def manifest(label, model, seeds, sample):
    return {
        "sim": digest(BIN),
        "graph": digest(GRAPH),
        "actors": list(map(digest, weights(label))),
        "starts": list(seeds),
        "T": 1.5 if sample else 1,
        "relation": model,
    }


def episode(job):
    path, label, model, h, s, sample = job
    name = path / f"{h}-{s}.gz"
    binary = name.with_suffix(".bin")
    if name.exists() and (not sample or binary.exists()):
        audit(read(name)[0], model, sample)
        return
    a, b, d = weights(label)
    raw = subprocess.check_output(
        [
            BIN,
            a,
            b,
            h,
            str(s),
            "trace-cal" if sample else "trace-eval",
            binary if sample else "-",
            "--draft",
            d,
        ],
        env=dict(os.environ, SPIRE_RELATION=str(path / "relation.json")),
    )
    g = json.loads(raw)
    audit(g, model, sample)
    if g.get("cap") and (sample or g["won"]):
        raise ValueError("cap")
    tmp = name.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(name)
    print(path, h, s, g["won"], len(g["picks"]), flush=True)


def run(cells, seeds, sample, jobs=11):
    graph()
    for path, label, model in cells:
        path.mkdir(parents=True, exist_ok=True)
        write(path / "config.json", manifest(label, model, seeds, sample))
        write(path / "relation.json", model)
    with ThreadPoolExecutor(jobs) as pool:
        list(
            pool.map(
                episode,
                [
                    (path, label, model, h, s, sample)
                    for path, label, model in cells
                    for s in seeds
                    for h in ROLES
                ],
            )
        )
    for path, label, model in cells:
        write(path / "config.json", manifest(label, model, seeds, sample))
        write(path / "relation.json", model)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arms", nargs="*")
    cli.add_argument("--jobs", type=int, default=11)
    args = cli.parse_args()
    run(
        [(OUT / ("train-" + k), "parent", spec(k)) for k in args.arms or ARMS],
        TRAIN,
        True,
        args.jobs,
    )
