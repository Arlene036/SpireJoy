"""Collect paired full on-policy episodes. The graph never sees the terminal reward."""

import argparse
import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from joy16_eval import PANELS, actors
from junction_data import write
from kg_build import BIN, BUILD, CHECKED, GRAPH, PRIOR, ROOT, links
from kg_rank import RANKED, RULE, rank
from soft_fit import actor_files
from v9_collect import ROLES, digest, read

TRAIN = range(97810000, 97810032)
EVAL = list(PANELS["dev"])[:24] + list(PANELS["fresh"])[:24]


@lru_cache
def inputs():
    data = links()
    if json.loads((BUILD / "examples/links.json").read_text()) != data:
        raise ValueError("stale mapping")
    return data


def prior(deck, offers, graph):
    points = {}
    seen = list(dict.fromkeys(card for card in deck if card in graph["sources"]))
    for i, source in enumerate(seen):
        w = 1 if i == 0 else 0.95 if i + 1 == len(seen) else 0.65
        for group in graph["sources"][source]:
            delta = w / (1 + sum(c in group for c in deck))
            for c in group:
                points[c] = 1 - (1 - points.get(c, 0)) * (1 - delta)
    return np.array(
        [
            points.get(graph["targets"].get(str(v)), 0) if k == 17 else 0
            for k, v in offers
        ],
        dtype=np.float32,
    )


def inspect(g, lam, sample):
    audit = {}
    for (_, _, offers, c, idx), (i, deck, k, raw) in zip(
        g["picks"], g["kg"], strict=True
    ):
        x = prior(deck, offers, inputs())
        if (
            i != idx
            or i in audit
            or not np.allclose(k, x, atol=1e-6, rtol=0)
            or not 0 <= c < len(k)
        ):
            raise ValueError("graph replay mismatch")
        z = (np.asarray(raw, dtype=np.float32) + lam * x) / (1.5 if sample else 1)
        if lam == 3:
            z = rank(np.asarray(raw, dtype=np.float32), lam * x, offers, sample)
        if not sample and np.argmax(z) != c:
            raise ValueError("unexpected greedy selection")
        audit[i] = (x, z, c)
    return audit


@lru_cache
def weights(label):
    if label == "parent":
        return actors("joy16")
    folder = ROOT / label
    files = actor_files(folder)
    if json.loads((folder / "summary.json").read_text())["actors"] != list(
        map(digest, files)
    ):
        raise ValueError("weights")
    return files


def folder(label, lam, sample):
    return ROOT / f"{'train' if sample else 'eval'}-{label}-{lam}"


def config(label, lam, sample):
    return {
        "actors": list(map(digest, weights(label))),
        "sim": digest(RANKED if lam == 3 else BIN),
        **({"ranking": digest(RULE)} if lam == 3 else {}),
        "graph": digest(GRAPH),
        "adapter": digest(PRIOR),
        "scale": lam,
        "temperature": 1.5 if sample else 1,
        "starts": list(TRAIN if sample else EVAL),
    }


def check(label, lam, sample):
    path = folder(label, lam, sample)
    if json.loads((path / "config.json").read_text()) != config(label, lam, sample):
        raise ValueError("changed inputs")
    return path


def run(cells, jobs):
    items = []
    inputs()
    for label, lam, sample in cells:
        path = folder(label, lam, sample)
        path.mkdir(exist_ok=True)
        write(path / "config.json", config(label, lam, sample))
        check(label, lam, sample)
    for s in TRAIN if cells[0][2] else EVAL:
        for role in ROLES:
            for a in cells:
                items.append((*a, s, role))

    def game(row):
        label, lam, sample, s, role = row
        path = folder(label, lam, sample) / f"{role}-{s}.gz"
        binary = path.with_suffix(".bin")
        if path.exists() and (not sample or binary.exists()):
            (g,) = read(path)
            inspect(g, lam, sample)
            return
        a, b, d = weights(label)
        args = [
            RANKED if lam == 3 else BIN,
            a,
            b,
            role,
            str(s),
            "trace-cal" if sample else "trace-eval",
            binary,
            "--draft",
            d,
        ]
        env = dict(os.environ, SPIRE_K=str(lam))
        try:
            result = subprocess.check_output(args, env=env, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            if (
                lam == 3
                or sample
                or b"multiple combat starts in a step" not in e.stderr
            ):
                print(e.stderr.decode(), flush=True)
                raise
            result = subprocess.check_output([CHECKED, *args[1:]], env=env)
            write(
                path.with_suffix(".observer.json"),
                {"sim": digest(CHECKED), "reason": "non-boss boundary"},
            )

        g = json.loads(result)
        records = inspect(g, lam, sample)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(result, compresslevel=2, mtime=0))
        tmp.replace(path)
        print(
            label,
            lam,
            role,
            s,
            g["won"],
            len(records),
            sum(bool(k.any()) for k, _, _ in records.values()),
            flush=True,
        )

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(game, items))
    for a in cells:
        check(*a)
    print("verified", cells, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("train", "eval", "pilot"))
    cli.add_argument("--jobs", type=int, default=10)
    a = cli.parse_args()
    if a.stage == "train":
        run([("parent", k, True) for k in (0, 1)], a.jobs)
    elif a.stage == "eval":
        run([(l, k, False) for k in (0, 1) for l in ("plain", "guided")], a.jobs)
    else:
        TRAIN = TRAIN[:1]
        ROOT = ROOT / "pilot"
        ROOT.mkdir(exist_ok=True)
        run([("parent", k, True) for k in (0, 1)], a.jobs)
