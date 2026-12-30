"""Capture blinded score rows and replay all legal actions at training roots.

The unmodified PPO collector sees only its original stream for combat, and its
original four for draft. Three new streams are separated at the subprocess
boundary to avoid accidentally mixing their outcomes into the sampler.
"""

import json
from threading import local

import numpy as np

from g53_screen import execute as simulate
from g55_bank import offset as fight_at
from g56_policy import offset
from g89_collect import battle_label
from g89_collect import rollout as original

state = local()
ROOTS = ("lead1", "lead2")


def execute(cmd, env):
    extended = env.get("SPIRE_FORK53") == "1,2"
    if extended:
        if env["SPIRE_REPS53"] != "1":
            raise ValueError("changed combat fork")
        env = dict(env, SPIRE_REPS53="4")
    proc = simulate(cmd, env)
    lines = proc.stdout.splitlines()
    g = json.loads(lines[0])
    state.table = {r[0]: (r[1], r[5]) for r in g["probes51"]}
    state.hard = {
        int(k)
        for k, b in g["bosses"].items()
        if not b["cleared"] and (b["room"] == "elite" or b["act"] == 2)
    }
    if extended:
        arms = list(map(json.loads, lines[1:]))
        j, act, _, _, n = arms[0]["fork"]
        f = fight_at(g, j, True)
        if j != g["restart62"] or [a["fork"] for a in arms] != [
            [j, act, u, i, n] for u in range(4) for i in range(n)
        ]:
            raise ValueError("unmatched legal alternatives")
        if any(
            a["practice"]
            or a["retry"]
            or a["restart62"]
            or ("cap" in a and a["cap"][0] != "turns")
            or any(a["bosses"][str(k)] != g["bosses"][str(k)] for k in range(f))
            for a in arms
        ):
            raise ValueError("invalid continuation")
        state.labels = [
            [battle_label(a, f) for a in arms[r * n : (r + 1) * n]] for r in range(4)
        ]
        proc.stdout = b"\n".join(lines[: 1 + n]) + b"\n"
    return proc


def rollout(job):
    state.labels = None
    try:
        meta, rows = original(job)
        if (job[6] in ROOTS and bool(job[5])) != (state.labels is not None):
            raise ValueError("unmatched repeated fork")
        if state.labels is not None:
            r = rows[0]
            if state.labels[0] != [
                a["streams"][0]["next_clear"] for a in r["branches"]
            ]:
                raise ValueError("first stream changed")
            # Only three streams are visible to the student. Held values are logged in meta.
            r["fit95"] = state.labels[:3]
            meta["probe95"] = state.labels
        for r in rows:
            if not r["is_combat"] or meta["raw"]:
                continue
            f, v = state.table.pop(r["index"])
            if not np.array_equal(offset(v), r["edge"][:, 0]):
                raise ValueError("different sampler")
            r["scores95"] = v
            r["hard95"] = f in state.hard
        if state.table:
            raise ValueError("unused combat menus")
        return meta, rows
    finally:
        state.__dict__.clear()
