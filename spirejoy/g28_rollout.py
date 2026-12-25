"""Collect combat menus with full-fight evidence alongside matched draft continuations."""

import json
import os
import subprocess
from pathlib import Path

from g28_build import BIN
from joyrm.combat28 import panel
from joyrm.scratch27 import evaluate
from v9_data import decode

OUT = Path("runs/g28")
PRE = Path("runs/g27/strong/final")


def collect(policy, hero, opening, stream, rows=None, sweep=False, graph=True):
    if sweep and rows is None:
        raise ValueError("sweep needs a trace")
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_RELATION=str(policy / ("edges.json" if graph else "off.json")),
    )
    env.pop("SPIRE_COMBAT_PANEL", None)
    if rows:
        env["SPIRE_COMBAT_PANEL"] = "1"
    mode = "sweep" if sweep else "trace-cal" if rows else "cal"
    blob = subprocess.check_output(
        [
            BIN,
            policy / "build.e2ew",
            policy / "combat.e2ew",
            hero,
            str(opening),
            mode,
            rows or "-",
        ],
        env=env,
        timeout=180,
    )
    first, *forks = map(json.loads, blob.splitlines())
    record = dict(
        hero=hero,
        opening=opening,
        stream=stream,
        floor=first["floor"],
        cap=int("cap" in first),
        steps=first["end"],
        **evaluate(first),
    )
    if rows is None:
        return record, first
    combat = panel(first)
    dense = []
    graph_rows = {r[0]: r[4] for r in first["kg"]}
    for r in decode(rows):
        if r["index"] >= first["end"]:
            raise ValueError("suffix in PPO data")
        if r["dtype"] == 10:
            r["edge"] = graph_rows[r["index"]]
        if r["index"] in combat:
            a, values = combat.pop(r["index"])
            if not r["is_combat"] or r["a"] != a or len(values) != r["n_classes"]:
                raise ValueError("mismatched panel")
            r["tactics"] = values
        if r["n_classes"] > 1 and (r["sample"] or "edge" in r or "tactics" in r):
            dense.append(r)
    if combat:
        raise ValueError("missing branch row")
    rows.unlink()
    if bool(forks) != bool(first["picks"] and sweep):
        raise ValueError("menu not swept")
    if forks:
        index, act, _, _, n = forks[0]["fork"]
        if [g["fork"] for g in forks] != [[index, act, 0, a, n] for a in range(n)]:
            raise ValueError("incomplete action coverage")
        if n > 1:
            (r,) = [r for r in dense if r["index"] == index]
            if "edge" not in r or n != r["n_classes"]:
                raise ValueError("action count mismatch")
            r["branches"] = [evaluate(g) for g in forks]
    return record, dense
