"""Matched menu sweeps and whole-combat samples. Only natural actions go to run PPO."""

import json
import os
import subprocess
from collections import Counter

from g30_rollout import panel
from g32_build import BIN
from g32_probe import validate
from joyrm.curriculum29 import local
from joyrm.settled30 import evaluate
from v9_data import decode

ARMS = ("win", "joint", "replay", "bridge", "strong")
BASE = 122100000
STEPS = 64


def outcome(g, *, full=False):
    x = evaluate(g, full=full)
    x["elite"] = int(
        any(b["cleared"] and b["room"] == "elite" for b in g["bosses"].values())
    )
    return x


def centered(results):
    if len(results) < 2:
        raise ValueError("need distinct samples")
    return [(v * len(results) - sum(results)) / (len(results) - 1) for v in results]


def practice(g, side, n, *, auxiliary=None):
    validate(g, n)
    rows = list(decode(side))
    side.unlink()
    if any(r["index"] != i or not r["is_combat"] for i, r in enumerate(rows)):
        raise ValueError("off-policy records")
    stats = Counter()
    out = []
    consumed = 0
    for key, trials in sorted(g["practice"].items(), key=lambda x: x[1][0][0]):
        room = g["bosses"][key]["room"]
        wins = [int(t[2]) for t in trials]
        stats.update(
            {
                room: 1,
                room + "_cleared": sum(wins),
                room + "_lost": 1 - wins[0],
                room + "_recovered": int(not wins[0] and any(wins)),
                room + "_mixed": int(0 < sum(wins) < len(wins)),
            }
        )
        targets = (
            wins
            if auxiliary is None
            else auxiliary(g["bosses"][key], trials, wins, stats)
        )
        for trial, adv in zip(trials, centered(targets), strict=True):
            start, end = trial[:2]
            if start != consumed or end > len(rows) or end <= start:
                raise ValueError("missing rehearsal")
            consumed = end
            if adv:
                out.extend((r, adv) for r in rows[start:end] if r["n_classes"] > 1)
    if consumed != len(rows):
        raise ValueError("extra rehearsal")
    stats.update(attempts=len(g["practice"]) * n, decisions=len(rows), used=len(out))
    return out, stats


def collect(policy, hero, opening, stream, path, sweep, rehearse):
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_RELATION=str(policy / "edges.json"),
        SPIRE_COMBAT_PANEL="1",
        SPIRE_HARD30="1",
    )
    env.pop("SPIRE_VERIFY32", None)
    side = path.with_suffix(".side")
    env["SPIRE_REHEARSE"] = "4" if rehearse else "0"
    env["SPIRE_SIDE32"] = str(side)
    raw = subprocess.check_output(
        [
            BIN,
            policy / "build.e2ew",
            policy / "combat.e2ew",
            hero,
            str(opening),
            "sweep" if sweep else "trace-cal",
            path,
        ],
        env=env,
        timeout=180,
    )
    g, *forks = map(json.loads, raw.splitlines())
    rounds, stats = practice(g, side, 4) if rehearse else ([], Counter())
    panels = panel(g, "settled")
    edges = {r[0]: r[4] for r in g["kg"]}
    rows = []
    for r in decode(path):
        j = r["index"]
        if j >= g["end"]:
            raise ValueError("draft suffix")
        if r["dtype"] == 10:
            r["edge"] = edges[j]
        if j in panels:
            act, opts = panels.pop(j)
            if r["a"] != act or len(opts) != r["n_classes"] or not r["is_combat"]:
                raise ValueError("combat menu")
            for v in opts:
                v["value"] = local(v, "delayed")
            r["tactics"] = opts
        if r["n_classes"] > 1 and (r["sample"] or "tactics" in r or "edge" in r):
            rows.append(r)
    path.unlink()
    if panels or bool(forks) != bool(sweep and g["picks"]):
        raise ValueError("coverage mismatch")
    if forks:
        i, act, _, _, n = forks[0]["fork"]
        if [v["fork"] for v in forks] != [[i, act, 0, j, n] for j in range(n)]:
            raise ValueError("incomplete sweep")
        if n > 1:
            (r,) = [r for r in rows if r["index"] == i]
            if r["n_classes"] != n or "edge" not in r:
                raise ValueError("bad menu")
            r["branches"] = [outcome(x) for x in forks]
    info = dict(
        hero=hero,
        opening=opening,
        stream=stream,
        floor=g["floor"],
        steps=g["end"],
        cap=int("cap" in g),
        **outcome(g),
    )
    return info, rows, rounds, stats
