"""Controlled replays of the two-stage scratch learner, one process per arm."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g90_train
import g92_policy
from v8_collect import digest

BASE = Path("runs/g93")
NEW = ("plain", "full", "unplug")
parent = g90_train.sources
configure = g90_train.configure
losses = g92_policy.losses


def sources(arm):
    files = ["GRAPH93_PLAN.md", "g93_train.py", "g92_policy.py", "g91_policy.py"]
    if arm == "full":
        files.append("g93_survival.py")
    return {**parent(), **{p: digest(Path(p)) for p in files}}


def plain(raw, teacher, mask, kind):
    original, extra, n = losses(raw, teacher, mask, kind)
    return original, extra * 0, n


def without_edges(pair):
    # The runner stores all 10 unweighted features even when their coefficients are zero.
    meta, rows = pair
    for row in rows:
        if row["dtype"] == 10:
            row["edge"] = np.zeros_like(row["edge"])
    return meta, rows


def run(arm, workers):
    if arm not in NEW:
        raise ValueError(arm)
    with ExitStack() as stack:
        stack.enter_context(
            patch.multiple(
                g90_train,
                Tutor=g92_policy.Practice,
                configure=lambda c, e, _: configure(c, e, "long"),
                sources=lambda: sources(arm),
            )
        )
        if arm == "plain":
            stack.enter_context(patch.object(g92_policy, "losses", plain))
        if arm == "full":
            from g93_survival import joint

            stack.enter_context(patch.object(g90_train, "joint", joint))
        if arm == "unplug":
            # Disable graph coefficients without changing the card temperature.
            old = g90_train.original

            def disabled(folder, h, s, stream, horizon, mode):
                c, e = old(folder, h, s, stream, horizon, mode, False)
                e["SPIRE_RELATION"] = str(Path(folder).parent / "step64/off.json")
                if (
                    json.loads(Path(e["SPIRE_RELATION"]).read_text())["coefficients"]
                    != [0] * 10
                ):
                    raise ValueError("graph still active")
                return c, e

            collect = g90_train.rollout
            stack.enter_context(
                patch.object(
                    g90_train, "rollout", lambda job: without_edges(collect(job))
                )
            )

            stack.enter_context(patch.object(g90_train, "original", disabled))
        g90_train.run(arm, workers, BASE / arm)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
