"""Paired stochastic policy test on fresh seeds and inference checks for Scratch 26."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

from effect_rules import load_vocab
from g26_build import BIN
from g26_play import HEROES, OUT, play
from v8_collect import digest

TEST = [*range(116303000, 116303500), *range(116901000, 116901500)]
MODELS = {
    "initial": "two/init",
    "pre": "two/pre",
    "two": "two/final",
    "joint": "joint/final",
    "win": "win/final",
}
RESULT = Path("results/graph26.json")
STREAM = 41


def encode(d):
    return json.dumps(d, sort_keys=True, ensure_ascii=False, allow_nan=False)


def identity(policy):
    return {
        k: digest(policy / n)
        for k, n in (
            ("combat", "combat.e2ew"),
            ("build", "build.e2ew"),
            ("edges", "edges.json"),
        )
    }


def replay(job):
    key, h, s = job
    folder = OUT / MODELS[key]
    record, g = play(folder, h, s, STREAM, "sample")
    high = 0
    if record["won"]:
        from pulse_reward import Pulse

        p = Pulse(h)
        final = {
            k: b
            for k, b in g["bosses"].items()
            if b["act"] == 3 and b["room"] == "boss"
        }
        if len(final) != 2:
            raise ValueError("bad final fights")
        high = int(p.target({"won": True, "bosses": final}) >= p.reference["cut"])
    swaps = 0
    for menu, info in zip(g["picks"], g["kg"], strict=True):
        if menu[-1] != info[0]:
            raise ValueError("mismatched menu")
        swaps += int(np.argmax(info[3]) != np.argmax(info[5]))
    return dict(**record, high=high, swaps=swaps)


def run(key, jobs):
    folder = OUT / MODELS[key]
    config = {
        "model": identity(folder),
        "mode": "sample",
        "stream": STREAM,
        "bin": digest(BIN),
        "evaluator": digest(Path(__file__)),
        "rule": digest(Path("joyrm/scratch26.py")),
    }
    path = OUT / f"eval-{key}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".pending")
    with ThreadPoolExecutor(jobs) as pool, tmp.open("w") as f:
        print(encode(config), file=f)
        for i, r in enumerate(
            pool.map(replay, ((key, h, s) for s in TEST for h in HEROES)), start=1
        ):
            print(encode(r), file=f)
            if i % 200 == 0:
                print(key, i, flush=True)
    tmp.replace(path)


def read(key):
    folder = OUT / MODELS[key]
    alias = (
        "initial"
        if key == "win" and identity(folder) == identity(OUT / MODELS["initial"])
        else key
    )
    with (OUT / f"eval-{alias}.jsonl").open() as f:
        config = json.loads(next(f))
        records = list(map(json.loads, f))
    if (
        config["model"] != identity(folder)
        or config["bin"] != digest(BIN)
        or config["evaluator"] != digest(Path(__file__))
        or config["rule"] != digest(Path("joyrm/scratch26.py"))
        or config["stream"] != STREAM
    ):
        raise ValueError("stale evaluation")
    if [(r["seed"], r["hero"]) for r in records] != [
        (s, h) for s in TEST for h in HEROES
    ]:
        raise ValueError("incomplete seeds")
    return {"source": alias, **config}, records


def summarize(rows, vocab):
    attempts = Counter()
    chosen = Counter()
    skipped = 0
    for g in rows:
        for _, _, options, a, _ in g["picks"]:
            ids = [
                vocab[i][1].removesuffix("_CARD") if k == 17 else None
                for k, i in options
            ]
            attempts.update(set(ids) - {None})
            if options[a][0] == 18:
                skipped += 1
            if ids[a] is not None:
                chosen[ids[a]] += 1
    wins = sum(r["won"] for r in rows)
    high = sum(r["high"] for r in rows)
    return {
        "runs": len(rows),
        "wins": wins,
        "high": high,
        "conditional": high / wins if wins else None,
        "means": {
            s: mean(g[s] for g in rows)
            for s in ("joy", "steps", "fights", "floor", "size")
        },
        "axes": {s: mean(g["axes"][s] for g in rows) for s in rows[0]["axes"]},
        "maximum": max(g["floor"] for g in rows),
        "reach": {
            str(i): sum(g["floor"] >= i for g in rows) for i in [2, 5, 10, 16, 17, 32]
        },
        "capped": sum(g["cap"] for g in rows),
        "menus": sum(len(g["picks"]) for g in rows),
        "skip": skipped,
        "swaps": sum(g["swaps"] for g in rows),
        "picks": {k: [chosen[k], n] for k, n in attempts.items()},
    }


def paired(a, b):
    delta = np.array(
        [
            [i[k] - j[k] for k in ("joy", "floor", "won", "high")]
            for i, j in zip(a, b, strict=True)
        ]
    )
    if len(delta) != len(TEST):
        raise ValueError("need both blocks")
    rng = np.random.default_rng(27601)
    draws = []
    for _ in range(50):
        ix = rng.integers(500, size=(100, 2, 500)) + np.array([0, 500])[None, :, None]
        draws.append(delta[ix].mean((1, 2)))
    bounds = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return np.vstack([delta.mean(0), bounds]).T.tolist()


def aggregate():
    vocab = load_vocab()
    cells = {}
    locks = {}
    raw = {}
    training = {}
    for arm in ("two", "joint", "win"):
        p = OUT / arm
        protocol = json.loads((p / "protocol.json").read_text())
        history = [
            json.loads(x) for x in (p / "updates.jsonl").read_text().splitlines()
        ]
        if (
            len(history) != 32
            or any(digest(Path(k)) != v for k, v in protocol["source"].items())
            or identity(p / "final") != json.loads((p / "complete.json").read_text())
        ):
            raise ValueError("partial or stale run")
        if (
            protocol["init"] != identity(OUT / MODELS["initial"])
            or history[0]["start"] != protocol["init"]
            or history[16]["start"] != identity(p / "pre")
        ):
            raise ValueError("unmatched training")
        training[arm] = {"protocol": protocol, "updates": history}
    for k in MODELS:
        locks[k], data = read(k)
        raw[k] = {h: [r for r in data if r["hero"] == h] for h in HEROES}
        cells[k] = {h: summarize(v, vocab) for h, v in raw[k].items()}
    comparisons = {
        a + "-" + b: {h: paired(raw[a][h], raw[b][h]) for h in HEROES}
        for a, b in [
            ("pre", "initial"),
            ("two", "pre"),
            ("two", "joint"),
            ("two", "win"),
        ]
    }
    RESULT.write_text(
        encode(
            {
                "locks": locks,
                "training": training,
                "cells": cells,
                "paired": comparisons,
                "columns": ["joy", "floor", "won", "high"],
                "seeds": TEST,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        aggregate()
    else:
        for name in sys.argv[2:]:
            run(name, int(sys.argv[1]))
