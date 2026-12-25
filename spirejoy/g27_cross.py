"""Cross training and inference with the graph added and removed."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

from effect_rules import load_vocab
from g26_eval import HEROES, STREAM, encode, identity
from g27_build import BIN
from g27_eval import contrast
from g27_graph import COEFS, crossed, fingerprint
from g27_rollout import OUT, PRE, collect
from g27_summary import METRICS, summarize27
from joyrm.scratch26 import ScratchJoy
from v8_collect import digest

BLOCK = [*range(117403000, 117403500), *range(117951000, 117951500)]
GRID = [(a, on) for a in COEFS for on in (False, True)]
REPORT = Path("results/graph27-cross.json")


def key(a, on):
    return a + ("-on" if on else "-off")


def verify(arm, on):
    p = crossed(arm, on)
    folder = OUT / arm
    state = identity(p)
    real = json.loads((folder / "complete.json").read_text())
    if real != identity(folder / "final") or any(
        real[k] != state[k] for k in ("build", "combat")
    ):
        raise ValueError("actor mismatch")
    if json.loads((p / "edges.json").read_text()) != {
        "coefficients": COEFS["strong" if on else "blind"]
    }:
        raise ValueError("invalid readout")
    return {
        "model": state,
        "stream": STREAM,
        "runner": digest(BIN),
        "evaluation": digest(Path(__file__)),
    }


def trial(job):
    arm, on, h, s = job
    r, g = collect(crossed(arm, on), h, s, STREAM)
    high = 0
    if r["won"]:
        from pulse_reward import Pulse

        final = {
            k: b
            for k, b in g["bosses"].items()
            if b["act"] == 3 and b["room"] == "boss"
        }
        if len(final) != 2:
            raise ValueError("missing final bosses")
        pulse = Pulse(h)
        high = int(
            pulse.target({"won": True, "bosses": final}) >= pulse.reference["cut"]
        )
    played = {
        a[2]
        for b in g["bosses"].values()
        for _, (_, _, _, a) in b["events"]
        if a[0] == "play"
    }
    shifts = Counter()
    supported = []
    for p, d in zip(g["picks"], g["kg"], strict=True):
        _, _, options, j, i = p
        ix, _, delta, bare, features, full = d
        if i != ix or len(features) != len(options):
            raise ValueError("menu mismatch")
        q = np.array(features) @ COEFS["strong"]
        if not np.allclose(delta, q * int(on), atol=5e-6):
            raise ValueError("wrong logit correction")
        if q.max() > 0:
            shifts["supported"] += 1
            shifts["taken"] += int(q[j] > 0)
            supported.append(int(q[j] > 0))
        shifts["swaps"] += int(np.argmax(bare) != np.argmax(full))
    prev = ScratchJoy().evaluate(g["bosses"].values())
    return dict(
        **r,
        old=prev["joy"],
        prior_reuse=prev["axes"]["reuse"],
        high=high,
        swaps=shifts["swaps"],
        size=len(g["deck"]),
        picks=g["picks"],
        graph=shifts,
        played=sorted(played),
        act1=int(r["acts"] >= 1),
        act2=int(r["acts"] >= 2),
        supported_takes=sum(supported),
        chain=r["axes"]["chain"],
    )


def read(arm, on):
    p = OUT / f"{key(arm, on)}.jsonl"
    with p.open() as f:
        if json.loads(next(f)) != verify(arm, on):
            raise ValueError("unmatched evaluation")
        rows = list(map(json.loads, f))
    if [(x["opening"], x["hero"]) for x in rows] != [
        (s, h) for s in BLOCK for h in HEROES
    ]:
        raise ValueError("unmatched starts")
    return {h: [x for x in rows if x["hero"] == h] for h in HEROES}


def run(arm, on, workers):
    path = OUT / f"{key(arm, on)}.jsonl"
    if path.exists():
        read(arm, on)
        return
    tmp = path.with_suffix(".tmp")
    header = verify(arm, on)
    with ThreadPoolExecutor(workers) as pool, tmp.open("x") as f:
        print(encode(header), file=f)
        for i, r in enumerate(
            pool.map(trial, [(arm, on, h, s) for s in BLOCK for h in HEROES]), 1
        ):
            print(encode(r), file=f)
            if i % 500 == 0:
                print(key(arm, on), i, flush=True)
    if header != verify(arm, on):
        raise ValueError("changed actors")
    tmp.replace(path)


def training(arm):
    p = OUT / arm
    meta = json.loads((p / "protocol.json").read_text())
    hist = list(map(json.loads, (p / "history.jsonl").read_text().splitlines()))
    if (
        meta["start"] != identity(PRE)
        or meta["source"] != fingerprint()
        or len(hist) != 48
    ):
        raise ValueError("training differs")
    if any(
        x["start"]["edges"] != meta["training"]["edges"] or x["maxerr"] > 0.0005
        for x in hist
    ):
        raise ValueError("unfrozen or off-policy")
    return {
        k: sum(d[k] for d in hist)
        for k in (
            "sweeps",
            "options",
            "distinct",
            "winning_options",
            "won",
            "cap",
            "acts",
            "steps",
        )
    } | {"maxerr": max(d["maxerr"] for d in hist)}


def summarize():
    history = {k: training(k) for k in COEFS}
    data = {key(*g): read(*g) for g in GRID}
    locks = {key(*g): verify(*g) for g in GRID}
    vocab = load_vocab()
    cells = {}
    for k, d in data.items():
        cells[k] = {}
        for h, rows in d.items():
            cell = summarize27(rows, vocab)
            cell["mean_support"] = mean(x["supported_takes"] for x in rows)
            cells[k][h] = cell
            print(
                k, h, cell["wins"], cell["act1"], cell["means"]["floor"], cell["graph"]
            )
    paired = {
        a + "_" + b: {
            h: contrast(data[a][h], data[b][h], (*METRICS, "chain", "supported_takes"))
            for h in HEROES
        }
        for a, b in (
            ("strong-on", "blind-off"),
            ("strong-off", "blind-off"),
            ("strong-on", "blind-on"),
            ("blind-on", "blind-off"),
            ("strong-on", "strong-off"),
        )
    }
    REPORT.write_text(
        encode({"history": history, "cells": cells, "paired": paired, "locks": locks})
        + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        summarize()
    else:
        for arm, on in GRID:
            if key(arm, on) in sys.argv[2:]:
                run(arm, on, int(sys.argv[1]))
