"""Add combat forks beside, never in place of, natural trajectories."""

import json
import os
import subprocess
from functools import partial

from g32_build import BIN
from g32_rollout import practice
from joyrm.hard35 import failures
from joyrm.settled30 import evaluate
from v9_data import decode


def fights(g):
    out = {}
    for idx, j, _, start, actual, options in g["combat_panel"]:
        b = g["bosses"][str(j)]
        if (
            idx in out
            or len(options) < 2
            or [v[0] for v in options] != list(range(len(options)))
            or options[actual][1:]
            != [b["cleared"], b["events"][start:], b["observed"][start:]]
        ):
            raise ValueError("unverified combat sweep")
        out[idx] = (
            actual,
            [{"value": float(v[1]), "clear": bool(v[1])} for v in options],
        )
    return out


def collect(policy, hero, opening, stream, path, sweep):
    side = path.with_suffix(".side")
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_RELATION=str(policy / "edges.json"),
        SPIRE_COMBAT_PANEL="1",
        SPIRE_HARD30="1",
        SPIRE_REHEARSE="4",
        SPIRE_SIDE32=str(side),
    )
    env.pop("SPIRE_VERIFY32", None)
    blob = subprocess.check_output(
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
    g, *forks = map(json.loads, blob.splitlines())
    rounds, stats = practice(g, side, 4, auxiliary=partial(failures, apply=True))
    panels = fights(g)
    edges = {r[0]: r[4] for r in g["kg"]}
    rows = []
    tactics = []
    for r in decode(path):
        j = r["index"]
        if j >= g["end"]:
            raise ValueError("draft suffix in natural log")
        if r["dtype"] == 10:
            r["edge"] = edges[j]
        if j in panels:
            act, opts = panels.pop(j)
            if act != r["a"] or r["n_classes"] != len(opts) or not r["is_combat"]:
                raise ValueError("combat menu mismatch")
            tactics.append(dict(r, tactics=opts))
        if r["n_classes"] > 1 and (r["sample"] or "edge" in r):
            rows.append(r)
    path.unlink()
    if panels or bool(forks) != bool(sweep and g["picks"]):
        raise ValueError("coverage gap")
    if forks:
        i, act, _, _, n = forks[0]["fork"]
        if [v["fork"] for v in forks] != [[i, act, 0, j, n] for j in range(n)] or any(
            "cap" in v for v in forks
        ):
            raise ValueError("incomplete draft sweep")
        if n > 1:
            (row,) = [r for r in rows if r["index"] == i]
            # Same independent suffix stream for every action, as in g31_fresh.
            if row["n_classes"] != n or "edge" not in row:
                raise ValueError("draft menu mismatch")
            row["branches"] = [evaluate(v, full=True) for v in forks]
    record = dict(
        hero=hero,
        opening=opening,
        stream=stream,
        floor=g["floor"],
        cap=int("cap" in g),
        steps=g["end"],
        **evaluate(g, full=True),
    )
    return (record, rows), tactics, rounds, stats
