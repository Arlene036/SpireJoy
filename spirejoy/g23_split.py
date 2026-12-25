"""Exploratory follow-up. Split stochastic build decisions into reward menus and other actions.

One stream for every legal option, paired with the first build-only stream.
Never used for updates. The second stream is consumed to retain alignment
at the second selected menu. A greedy decision still consumes a policy draw.
"""

import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g17_collect
import g23_data
import g23_sample as source
from g17_data import route, split_rows
from g21_collect import BASE, ROLES, ROOT, TRAIN, choose, digest, pin, read, write
from g22_counter import highlights
from g22_data import SAMPLES, rng_states
from g22_signal import cluster
from pulse_reward import Pulse
from v9_data import decode

OUT = source.OUT / "split"
TRACE = source.TRACE.with_name("split23.rs")
BIN = source.BIN.with_name("split23")
ARMS = ("draft", "other")
ALL = ("greedy", *ARMS, "build")


def build():
    src = source.template(source.SOURCE.read_text())
    for a, b in [
        ('"build" => row.is_combat,', '"draft" => d.dtype != dt::CARD_REWARD,'),
        (
            '"combat" => !row.is_combat,',
            '"other" => row.is_combat || d.dtype == dt::CARD_REWARD,',
        ),
        ('"build"|"combat"', '"draft"|"other"'),
        ('suffix=="combat"', 'suffix=="other"'),
        ("for a in 0..r.n {", "if rep==2 {continue;}\n            for a in 0..r.n {"),
    ]:
        if src.count(a) != 1:
            raise ValueError(a)
        src = src.replace(a, b)
    TRACE.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", TRACE], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--example",
            "split23",
            "-j",
            "2",
        ],
        cwd=source.BUILD,
        check=True,
    )


def plan():
    g23_data.validate()
    return {
        "measure": digest(g23_data.RESULT),
        "original": digest(source.RESULT),
        "code": digest(Path(__file__)),
        "generated": digest(TRACE),
        "engine": digest(BIN),
        "modes": list(ARMS),
        "stream": 1,
        "starts": TRAIN,
    }


def run(n):
    for k in ARMS:
        (OUT / k).mkdir(parents=True, exist_ok=True)
    pin(OUT / "plan.json", plan())
    base = json.loads((source.PREV / "start/labels.json").read_text())
    jobs = [
        (k, h, s, base[f"{h}-{s}"]["files"]) for s in TRAIN for h in ROLES for k in ARMS
    ]
    with (
        patch.multiple(source, OUT=OUT, BIN=BIN),
        patch.object(g17_collect, "REPS", (1,)),
        ThreadPoolExecutor(n) as pool,
    ):
        pin(OUT / "inputs.json", dict(pool.map(source.sample, jobs)))


def voluntary(k, row):
    return route(row) == {"build": 0, "combat": 1}[k]


def audit(k, h, s, path, g, cfg, locks):
    parent, *lines = read(path)
    if g != parent or locks[k + "/" + path.stem] != [
        digest(path),
        digest(path.with_suffix(".tail")),
    ]:
        raise ValueError("wrong observations")
    idx = choose(g, h, s)
    with patch.object(g17_collect, "REPS", (1,)):
        g17_collect.verify(g, lines, idx)
    rng = rng_states(h, s, idx)
    stats = Counter()
    with patch.object(g23_data, "voluntary", voluntary):
        label = {"draft": "build", "other": "combat"}[k]
        for b, rows in split_rows(lines, decode(path.with_suffix(".tail"))):
            i, _, r, _, _ = b["fork"]
            stats.update(g23_data.check(label, b, rows, rng[i, r], cfg))
            stats.update(runs=1, caps=int(bool(b.get("cap"))))
    return lines, stats


def panel(games, rep, pulse):
    chosen = [
        {**g, "fork": [*g["fork"][:2], 1, *g["fork"][3:]]}
        for g in games
        if g["fork"][2] == rep
    ]
    y = highlights(chosen, pulse, {g["fork"][0]: (1, g["fork"][4]) for g in chosen})
    out = {k: np.zeros((v.size, 2)) for k, v in y.items()}
    for g in chosen:
        i, _, _, a, _ = g["fork"]
        out[i][a] = int(g["won"]), y[i][0, a]
    return out


def summarize(panels):
    out = {}
    for k in ALL:
        totals = np.concatenate([a for row in panels for a in row[k].values()])
        out[k] = {
            "total": len(totals),
            "wins": int(totals[:, 0].sum()),
            "high": int(totals[:, 1].sum()),
        }
    rows = []
    for row in panels:
        if any(list(row[k]) != list(row["greedy"]) for k in ALL):
            raise ValueError("unpaired menus")
        g, d, o, b = [
            np.mean([a.mean(0) for a in row[k].values()], axis=0) for k in ALL
        ]
        rows.append([d - g, o - g, b - g, b - d - o + g, d - o])
    for j, k in enumerate(
        ("draft", "other", "build", "interaction", "draft_minus_other")
    ):
        out[k + "_effect"] = cluster(np.asarray(rows)[:, j, :])
    return out


def analyze():
    pin(OUT / "plan.json", plan())
    locks = json.loads((OUT / "inputs.json").read_text())
    primary = json.loads((source.OUT / "inputs.json").read_text())
    original = json.loads((SAMPLES / "inputs.json").read_text())
    cfg = json.loads((ROOT / BASE / "relation.json").read_text())
    result = {
        "plan": plan(),
        "inputs": digest(OUT / "inputs.json"),
        "columns": ["W", "high"],
    }
    for h in ROLES:
        stats = {k: Counter() for k in ARMS}
        pulse = Pulse(h)
        rows = []
        for s in TRAIN:
            name = f"{h}-{s}"
            a, b = SAMPLES / (name + ".gz"), source.OUT / "build" / (name + ".gz")
            if (
                digest(a) != original[name][0]
                or digest(b) != primary["build/" + name][0]
            ):
                raise ValueError("changed control")
            parent, *ref = read(a)
            g, *both = read(b)
            if g != parent:
                raise ValueError("unpaired controls")
            cell = {"greedy": panel(ref, 9, pulse), "build": panel(both, 1, pulse)}
            for k in ARMS:
                lines, count = audit(k, h, s, OUT / k / (name + ".gz"), g, cfg, locks)
                stats[k].update(count)
                cell[k] = panel(lines, 1, pulse)
            rows.append(cell)
        result[h] = {**summarize(rows), "audits": stats}
        print(h, result[h]["draft_effect"], result[h]["other_effect"], flush=True)
    write(Path("results/graph23-split.json"), result)


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    if sys.argv[1].isdigit():
        run(int(sys.argv[1]))
    analyze()
