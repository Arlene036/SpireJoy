"""Replay all early draft options in a selected Silent case. Diagnostic only."""

import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import STREAM, encode, identity
from g30_build import BUILD, TARGET
from g30_rollout import collect
from g32_rollout import outcome
from g33_design import PRE
from v8_collect import digest

BIN = BUILD / "target/release/examples/case33"
START = 123901231
COUNT = 64


def build():
    src = TARGET.with_name("probe33.rs").read_text()
    if src.count('"sweep" => 0..5,') != 1:
        raise ValueError("wrong probe source")
    path = TARGET.with_name("case33.rs")
    path.write_text(src.replace('"sweep" => 0..5,', f'"sweep" => 0..{COUNT + 1},'))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "case33",
            "--locked",
            "--release",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def counters(v):
    r = outcome(v)
    bosses = [b for b in v["bosses"].values() if b["room"] == "boss" and b["act"] == 1]
    if len(bosses) > 1:
        raise ValueError("multiple first bosses")
    return Counter(
        joy=r["joy"],
        elite=r["elite"],
        reward=0.5 * (r["joy"] + r["won"])
        + 0.15 * r["elite"]
        + 0.35 * (r["acts"] >= 1),
        attempts=1,
        boss=len(bosses),
        act1=int(r["acts"] >= 1),
        act2=int(r["acts"] >= 2),
        won=int(r["won"]),
        played=sum(
            e[0] == "play" and e[2] == "SHIV"
            for b in bosses
            for _, (_, _, _, e) in b["events"]
        ),
    )


def inspect(game, p):
    act, floor, options, chosen, i = p
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(PRE / "edges.json"),
        SPIRE_STREAM=str(STREAM),
    )
    for k in ("SPIRE_COMBAT_PANEL", "SPIRE_HARD30"):
        env.pop(k, None)
    data = subprocess.check_output(
        [
            BIN,
            PRE / "build.e2ew",
            PRE / "combat.e2ew",
            "Silent",
            str(START),
            "sweep",
            os.devnull,
            str(i),
        ],
        env=env,
        timeout=240,
    )
    g, *rows = map(json.loads, data.splitlines())
    n = len(options)
    if g != game or [v["fork"] for v in rows] != [
        [i, act, t, a, n] for t in range(COUNT + 1) for a in range(n)
    ]:
        raise ValueError("sweep mismatch")
    if any(
        g[k] != rows[chosen][k] for k in ("bosses", "deck", "won", "floor", "removals")
    ):
        raise ValueError("factual replay failed")
    graph = next(e for e in g["kg"] if e[0] == i)
    vocab = load_vocab()
    out = []
    by_option = [[counters(v) for v in rows[n + j :: n]] for j in range(n)]
    for j, (k, a) in enumerate(options):
        totals = Counter()
        for v in by_option[j]:
            totals.update(v)
        if totals["attempts"] != COUNT or k not in (17, 18):
            raise ValueError("unexpected branch")
        totals["joy"] /= COUNT
        totals["reward"] /= COUNT
        ix = np.random.default_rng(3312).integers(COUNT, size=(5000, COUNT))
        pairs = {}
        for key in ("reward", "joy", "act1", "act2", "won"):
            d = np.asarray(
                [
                    x[key] - y[key]
                    for x, y in zip(by_option[j], by_option[chosen], strict=True)
                ]
            )
            pairs[key] = [
                float(d.mean()),
                *np.quantile(d[ix].mean(1), [0.025, 0.975]).tolist(),
            ]
        out.append(
            dict(
                action=vocab[a][1] if k == 17 else "skip",
                factual=int(j == chosen),
                difference_from_factual=pairs,
                offset=round(graph[-1][j] - graph[3][j], 4),
                **totals,
            )
        )
    print(floor, [(v["action"], v["act1"], v["act2"]) for v in out], flush=True)
    return {"floor": floor, "options": out}


def main():
    game = collect(PRE, "Silent", START, STREAM)[1]
    with ThreadPoolExecutor(3) as pool:
        menus = list(
            pool.map(
                lambda p: inspect(game, p),
                [p for p in game["picks"] if p[0] == 1 and p[1] < 16],
            )
        )
    data = {
        "parent": identity(PRE),
        "runner": digest(BIN),
        "menus": menus,
        "repeats": COUNT,
    }
    Path("results/graph33-example.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        main()
