"""Restore the parent's prefix. Sample both towers from the first Act II decision."""

import json
import os
import subprocess
from collections import Counter

from g26_eval import STREAM
from g32_rollout import outcome
from g37_credit import adjust
from g40_build import BIN
from g40_design import PRE
from joyrm.finish39 import adjust as guard
from v9_data import decode


def run(job):
    policy, h, s, salt, path = job
    if (policy / "edges.json").read_bytes() != (PRE / "edges.json").read_bytes():
        raise ValueError("suffix graph changed")
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(PRE / "edges.json"),
        SPIRE_VISITOR39=str(policy),
        SPIRE_SUFFIX40=str(salt),
        VECLIB_MAXIMUM_THREADS="1",
    )
    g = json.loads(
        subprocess.check_output(
            [
                BIN,
                PRE / "build.e2ew",
                PRE / "combat.e2ew",
                h,
                str(s),
                "trace-cal" if path else "cal",
                path or "-",
            ],
            env=env,
            timeout=180,
        )
    )
    start = g["boundary"]
    if start is None or not any(
        b["act"] == 1 and b["room"] == "boss" and b["cleared"]
        for b in g["bosses"].values()
    ):
        raise ValueError("missing prefix")
    tail = dict(g, bosses={k: b for k, b in g["bosses"].items() if b["act"] >= 2})
    rec = dict(
        hero=h,
        opening=s,
        stream=salt,
        cut=start,
        cap=int("cap" in g),
        floor=g["floor"],
        **guard(tail, outcome(tail, full=True)),
    )
    rows = []
    if path:
        edges = {x[0]: x[4] for x in g["kg"]}
        for r in decode(path):
            if r["index"] < start or r["n_classes"] < 2:
                continue
            if r["dtype"] == 10:
                r["edge"] = edges[r["index"]]
            if "edge" in r or r["sample"]:
                rows.append(r)
        path.unlink()
    return rec, rows, g


def pairs(samples, alpha):
    episodes = []
    tally = Counter()
    for (x, rows, g), (y, rows2, u) in zip(samples[::2], samples[1::2], strict=True):

        def prefix(v):
            return [
                {k: b for k, b in v["bosses"].items() if b["act"] == 1},
                [m for m in v["picks"] if m[0] == 1],
            ]

        if (
            x["cut"] != y["cut"]
            or prefix(g) != prefix(u)
            or x["stream"] == y["stream"]
            or (x["hero"], x["opening"]) != (y["hero"], y["opening"])
        ):
            raise ValueError("suffix mismatch")
        if x["cap"] or y["cap"]:
            tally.update(excluded=2)
            continue
        for a, path in ((x, rows), (y, rows2)):
            episodes.append((adjust(a, alpha), path))
            tally.update(
                paths=1,
                passed=a["acts"],
                cleared=a["cleared"],
                won=a["won"],
                rows=len(path),
                build=sum(not r["is_combat"] for r in path),
            )
    return episodes, dict(tally)
