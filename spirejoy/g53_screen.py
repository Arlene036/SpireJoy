"""Identify the non-draft decisions responsible for the previous survival gap."""

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g51_clean import policy
from g52_more import header
from g52_play import setup
from g53_runner import BIN, GROUPS
from joyrm.settled30 import evaluate
from v8_collect import digest

BASE = Path("runs/g53")
DEV = list(range(146100000, 146100128))
TEST = [s + i for s in (147300000, 147500000, 147700000, 147900000) for i in range(250)]
TYPES = {"base": (), **GROUPS, "all": tuple(y for g in GROUPS.values() for y in g)}


def string(values):
    return ",".join(map(str, values))


def command(h, s, types=(), *, name="search52", mode="cal", dst="-", audit=False):
    cmd, env = setup(name, h, s, mode, dst, audit=audit)
    cmd[0] = BIN
    if types:
        env.update(
            SPIRE_NAV53=str(policy("ref51")[0] / "build.e2ew"),
            SPIRE_KIND53=string(types),
        )
    return cmd, env


def execute(cmd, env):
    proc = subprocess.run(cmd, check=False, env=env, capture_output=True, timeout=240)
    if proc.returncode:
        raise RuntimeError((cmd[3:5], proc.stderr[-750:]))
    return proc


def replay(task):
    key, h, s = task
    cmd, env = command(h, s, TYPES[key])
    env["SPIRE_ROUTES47"] = "1"
    p = execute(cmd, env)
    g = json.loads(p.stdout)
    if "cap" in g or g["practice"] or g["retry"]:
        raise ValueError("invalid development run")
    steps = list(map(json.loads, p.stderr.splitlines()))
    if [x[0] for x in steps] != list(range(g["end"])):
        raise ValueError("lost steps")
    if key in ("base", "all") and s < DEV[0] + 10:
        cmd, env = setup("search52", h, s, audit=False)
        if key == "all":
            cmd[1] = policy("ref51")[0] / "build.e2ew"
        old = json.loads(execute(cmd, env).stdout)
        if any(
            g[k] != old[k]
            for k in ("picks", "bosses", "deck", "won", "floor", "probes51")
        ):
            raise ValueError("fallback parity")
    v = evaluate(g, full=True)
    return {
        "hero": h,
        "opening": s,
        "floor": g["floor"],
        "won": v["won"],
        "act1": int(v["acts"] > 0),
        "J": v["joy"],
        "steps": steps,
    }


def origin():
    return {
        "source": header("route52"),
        "runner": digest(BIN),
        "code": {
            k: digest(Path(k))
            for k in ("g53_runner.py", "g53_screen.py", "GRAPH53_PLAN.md")
        },
    }


def main(n):
    out = {"origin": origin(), "cells": {}}
    with ProcessPoolExecutor(n) as pool:
        for key, kinds in TYPES.items():
            data = list(pool.map(replay, [(key, h, s) for s in DEV for h in HEROES]))
            if key == "base":
                base = data
            for u, w in zip(data, base, strict=True):
                if (u["hero"], u["opening"]) != (w["hero"], w["opening"]):
                    raise ValueError("mispaired")
                delta = next(
                    (
                        (a, b)
                        for a, b in zip(u["steps"], w["steps"], strict=False)
                        if a != b
                    ),
                    None,
                )
                if delta:
                    a, b = delta
                    if a[:3] != b[:3] or a[1] not in kinds:
                        raise ValueError("unrelated first change")
                elif any(u[k] != w[k] for k in ("steps", "floor", "won", "J")):
                    raise ValueError("no divergent action")
                u["changed"] = int(delta is not None)
            row = {}
            for h in HEROES:
                subset = [r for r in data if r["hero"] == h]
                row[h] = {
                    k: sum(r[k] for r in subset)
                    for k in ("act1", "won", "changed", "floor", "J")
                }
            out["cells"][key] = row
            print(
                key,
                [
                    (v["act1"], v["changed"], round(v["floor"] / len(DEV), 2))
                    for v in row.values()
                ],
                flush=True,
            )
    out["winner"] = max(
        GROUPS,
        key=lambda k: tuple(
            sum(row[x] for row in out["cells"][k].values()) for x in ("act1", "floor")
        ),
    )
    print("selected", out["winner"])
    Path("results/graph53-screen.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
