"""Paired on-policy guided rollouts with replayable conditional action logits."""

import argparse
import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g5_build import BIN
from kg_rank import rank
from kg_run import (
    EVAL,
    GRAPH,
    ROLES,
    TRAIN,
    digest,
    inputs,
    prior,
    read,
    weights,
    write,
)

OUT = Path("runs/g5")
MODES = ("forward", "both", "rotate")
NAMES = dict(zip(MODES, ("dir5", "both5", "rot5"), strict=True))


def support(deck, name, graph):
    groups = [g for g in graph["sources"].get(name, []) if g]
    return sum(any(c in g for c in deck) for g in groups) / max(1, len(groups))


def offsets(deck, offers, graph, act, mode):
    x = prior(deck, offers, graph)
    if mode == "off":
        return np.zeros_like(x)
    if mode not in MODES or act not in (1, 2, 3):
        raise ValueError("bad guide")
    valid = []
    if mode != "forward":
        for i, (kind, vid) in enumerate(offers):
            name = graph["targets"].get(str(vid))
            if kind == 17 and name:
                valid.append(i)
                x[i] += (1 - x[i]) * support(deck, name, graph)
    if mode == "rotate":
        x[valid] = np.roll(x[valid], -1)
    return x * (6, 4, 2)[act - 1]


def audit(g, mode, sample):
    rows = {}
    for (act, _, offers, c, idx), (i, deck, delta, raw) in zip(
        g["picks"], g["kg"], strict=True
    ):
        x = offsets(deck, offers, inputs(), act, mode)
        if i != idx or idx in rows or not np.allclose(x, delta, atol=2e-6, rtol=0):
            raise ValueError("bad graph record")
        z = rank(np.array(raw, np.float32), x, offers, sample)
        if not sample and (
            z.argmax() != c or offers[np.argmax(raw)][0] != offers[c][0]
        ):
            raise ValueError("action replay or skip violation")
        rows[i] = (x, z, c)
    return rows


def folder(label, mode, sample):
    return OUT / f"{'train' if sample else 'eval'}-{label}-{mode}"


def config(label, mode, sample):
    return {
        "actors": list(map(digest, weights(label))),
        "graph": digest(GRAPH),
        "sim": digest(BIN),
        "mode": mode,
        "temperature": 1.5 if sample else 1,
        "starts": list(TRAIN if sample else EVAL),
    }


def check(label, mode, sample):
    path = folder(label, mode, sample)
    if json.loads((path / "config.json").read_text()) != config(label, mode, sample):
        raise ValueError("model or simulator changed")
    return path


def run(cells, sample, jobs):
    inputs()
    for label, mode in cells:
        path = folder(label, mode, sample)
        path.mkdir(exist_ok=True, parents=True)
        write(path / "config.json", config(label, mode, sample))
        check(label, mode, sample)

    def game(args):
        label, mode, h, s = args
        f = folder(label, mode, sample) / f"{h}-{s}.gz"
        binary = f.with_suffix(".bin")
        if f.exists() and (not sample or binary.exists()):
            (g,) = read(f)
            audit(g, mode, sample)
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
            env=dict(os.environ, SPIRE_GUIDE=mode),
        )
        g = json.loads(raw)
        audit(g, mode, sample)
        if g.get("cap") and (sample or g["won"]):
            raise ValueError("invalid cap")
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(raw, mtime=0, compresslevel=2))
        tmp.replace(f)
        print(label, mode, h, s, g["won"], g.get("cap"), len(g["picks"]), flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(
            pool.map(
                game,
                [
                    (l, m, h, s)
                    for l, m in cells
                    for s in (TRAIN if sample else EVAL)
                    for h in ROLES
                ],
            )
        )
    for l, m in cells:
        check(l, m, sample)
    print("complete", cells, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["train", "eval"])
    cli.add_argument("arms", nargs="*")
    cli.add_argument("--jobs", type=int, default=11)
    args = cli.parse_args()
    train = args.stage == "train"
    jobs = (
        [("parent", m) for m in args.arms or MODES]
        if train
        else [x.split("/") for x in args.arms]
    )
    run(jobs, train, args.jobs)
