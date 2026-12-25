"""Recheck combat alternatives without changing behavior, inputs, or the game RNG."""

import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from g30_rollout import panel
from g31_build import BIN
from joyrm.settled30 import evaluate
from v9_data import decode

OUT = Path("runs/g31")
PRE = Path("runs/g30/settled/step64")
ARMS = ("win", "joint", "steady", "repeat", "blind")
STEPS = 64
BASE = 121100000


def recover(options, other, top):
    decisive = len({v["clear"] for v in options}) > 1
    if not decisive:
        if other:
            raise ValueError("unexpected repeats")
        return [], Counter()
    if len(other) != 2 or any(
        len(x) != len(options) or any(type(y) is not bool for y in x) for x in other
    ):
        raise ValueError("missing paired follow-through")
    first = [int(v["clear"]) for v in options]
    total = [a + b + c for a, b, c in zip(first, *other, strict=True)]
    secure = [j for j, n in enumerate(total) if n == 3]
    n = sum(first)
    missed = not first[top]
    keep = secure if total[top] <= 1 else []
    return keep, Counter(
        repeated=1,
        extra_actions=2 * len(first),
        first_wins=n,
        three_wins=len(secure),
        first_top_lost=int(missed),
        top_lost_confirmed=int(missed and total[top] == 0),
        missed_secure=int(missed and bool(secure)),
        retained=int(bool(keep)),
        clean_sweep=int(bool(keep) and total[top] == 0),
    )


def collect(policy, hero, opening, stream, rows, sweep, repeat):
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_RELATION=str(policy / "edges.json"),
        SPIRE_COMBAT_PANEL="1",
        SPIRE_HARD30="1",
    )
    env.pop("SPIRE_REPEAT31", None)
    if repeat:
        env["SPIRE_REPEAT31"] = "1"
    cmd = [
        BIN,
        policy / "build.e2ew",
        policy / "combat.e2ew",
        hero,
        str(opening),
        "sweep" if sweep else "trace-cal",
        rows,
    ]
    blob = subprocess.check_output(cmd, env=env, timeout=180)
    game, *forks = map(json.loads, blob.splitlines())
    extra = {p[0]: p.pop() for p in game["combat_panel"]}
    values = panel(game, "settled")
    diag = Counter()
    picked = {m[0]: m[4] for m in game["kg"]}
    records = []
    for r in decode(rows):
        i = r["index"]
        if i >= game["end"]:
            raise ValueError("unexpected continuation")
        if r["dtype"] == 10:
            r["edge"] = picked[i]
        if i in values:
            act, opts = values.pop(i)
            if r["a"] != act or len(opts) != r["n_classes"] or not r["is_combat"]:
                raise ValueError("invalid panel")
            r["tactics"] = opts
            again = extra.pop(i)
            if repeat:
                r["rescue"], stat = recover(opts, again, int(r["logits"].argmax()))
                diag.update(stat)
                if r["rescue"]:
                    diag.update(
                        {
                            "target_kind_" + str(int(r["cls_kind"][j])): 1
                            for j in r["rescue"]
                        }
                    )
            elif again:
                raise ValueError("unrequested recheck")
        if r["n_classes"] > 1 and (r["sample"] or "edge" in r or "tactics" in r):
            records.append(r)
    rows.unlink()
    if values or extra or bool(forks) != bool(sweep and game["picks"]):
        raise ValueError("missing decisions")
    if forks:
        index, act, _, _, n = forks[0]["fork"]
        if [g["fork"] for g in forks] != [[index, act, 0, a, n] for a in range(n)]:
            raise ValueError("incomplete draft")
        if n > 1:
            (r,) = (r for r in records if r["index"] == index)
            if "edge" not in r or r["n_classes"] != n:
                raise ValueError("misaligned draft")
            r["branches"] = [evaluate(g) for g in forks]
    info = dict(
        hero=hero,
        opening=opening,
        stream=stream,
        floor=game["floor"],
        cap=int("cap" in game),
        steps=game["end"],
        **evaluate(game),
    )
    return info, records, diag
