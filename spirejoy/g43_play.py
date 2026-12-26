"""Sample each draft action under four held-out streams, plus a replay check."""

import json
import os
import subprocess
from collections import Counter
from functools import partial

from g32_rollout import practice
from g41_play import fights
from g43_build import BIN
from joyrm.hard35 import failures
from joyrm.settled30 import evaluate
from v9_data import decode


def verify(g, forks):
    i, act, _, _, n = forks[0]["fork"]
    if [v["fork"] for v in forks] != [
        [i, act, t, j, n] for t in range(5) for j in range(n)
    ]:
        raise ValueError("incomplete action or stream coverage")
    (menu,) = [m for m in g["picks"] if m[-1] == i]
    actual = menu[3]
    orig = forks[actual]
    if (
        len(menu[2]) != n
        or any(g[k] != orig[k] for k in ("bosses", "deck", "won", "floor", "removals"))
        or [m[:4] for m in orig["picks"]] != [m[:4] for m in g["picks"] if m[-1] > i]
    ):
        raise ValueError("factual replay mismatch")
    return i, n, actual


def collect(policy, hero, opening, stream, path, sweep, *, assist):
    side = path.with_suffix(".side")
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_RELATION=str(policy / "edges.json"),
    )
    if assist:
        env.update(
            SPIRE_COMBAT_PANEL="1",
            SPIRE_HARD30="1",
            SPIRE_REHEARSE="4",
            SPIRE_SIDE32=str(side),
        )
    out = subprocess.check_output(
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
    g, *forks = map(json.loads, out.splitlines())
    rounds, stats = (
        practice(g, side, 4, auxiliary=partial(failures, apply=True))
        if assist
        else ([], Counter())
    )
    panels = fights(g) if assist else {}
    edges = {r[0]: r[4] for r in g["kg"]}
    rows = []
    tactics = []
    for r in decode(path):
        j = r["index"]
        if j >= g["end"]:
            raise ValueError("unexpected suffix row")
        if r["dtype"] == 10:
            r["edge"] = edges[j]
        if j in panels:
            act, opts = panels.pop(j)
            if act != r["a"] or r["n_classes"] != len(opts) or not r["is_combat"]:
                raise ValueError("combat panel mismatch")
            tactics.append(dict(r, tactics=opts))
        if r["n_classes"] > 1 and (r["sample"] or "edge" in r):
            rows.append(r)
    path.unlink()
    if panels or bool(forks) != bool(sweep and g["picks"]):
        raise ValueError("menu coverage")
    if forks:
        i, n, actual = verify(g, forks)
        stats.update(replays=1, attempted=5 * n)
        if n > 1 and not any("cap" in f for f in forks):
            (r,) = [v for v in rows if v["index"] == i]
            if r["n_classes"] != n or "edge" not in r or r["a"] != actual:
                raise ValueError("bad menu")
            r["trials"] = [
                [evaluate(v, full=True) for v in forks[t * n : (t + 1) * n]]
                for t in range(1, 5)
            ]
        else:
            stats.update(withheld=1)
    rec = dict(
        hero=hero,
        opening=opening,
        stream=stream,
        floor=g["floor"],
        cap=int("cap" in g),
        steps=g["end"],
        **evaluate(g, full=True),
    )
    return (rec, rows), tactics, rounds, stats
