"""Three paired action sweeps. The direct rollout is never replaced."""

import json
import os
import subprocess

from g30_rollout import panel
from g32_rollout import outcome as original
from g32_rollout import practice
from g36_recover import check
from g39_build import BIN
from joyrm.finish39 import adjust
from v9_data import decode


def collect(policy, hero, opening, stream, path, sweep, guard):
    def outcome(game, *, full):
        old = original(game, full=full)
        return adjust(game, old) if guard else old

    temp = 1.0
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_DRAFT38=str(temp),
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_RELATION=str(policy / "edges.json"),
        SPIRE_COMBAT_PANEL="1",
        SPIRE_HARD30="1",
    )
    env.pop("SPIRE_VERIFY32", None)
    env.pop("SPIRE_RETRY34", None)
    side = path.with_suffix(".side")
    env["SPIRE_REHEARSE"] = "4"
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
    rounds, stats = practice(g, side, 4)
    panels = panel(g, "settled", full=True)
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
            r["tactics"] = opts
        if r["n_classes"] > 1 and (r["sample"] or "tactics" in r or "edge" in r):
            rows.append(r)
    path.unlink()
    if panels or bool(forks) != bool(sweep and g["picks"]):
        raise ValueError("coverage mismatch")
    if forks:
        i, act, _, _, n = forks[0]["fork"]
        if [v["fork"] for v in forks] != [
            [i, act, t, j, n] for t in range(3) for j in range(n)
        ]:
            raise ValueError("incomplete sweep")
        if n > 1:
            (r,) = [r for r in rows if r["index"] == i]
            if r["n_classes"] != n or "edge" not in r:
                raise ValueError("bad menu")
            factual = forks[r["a"]]
            if any(g[k] != factual[k] for k in ("bosses", "won", "floor", "deck")):
                raise ValueError("factual mismatch or capped branch")
            if any("cap" in x for x in forks):
                stats.update({"withheld_" + k: v for k, v in check(g, forks).items()})
            else:
                r["trials"] = [
                    [
                        dict(outcome(x, full=True), floor=x["floor"])
                        for x in forks[t * n : (t + 1) * n]
                    ]
                    for t in range(3)
                ]
    info = dict(
        hero=hero,
        opening=opening,
        stream=stream,
        floor=g["floor"],
        steps=g["end"],
        cap=int("cap" in g),
        **outcome(g, full=True),
    )
    return info, rows, rounds, stats
