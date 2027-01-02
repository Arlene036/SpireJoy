"""Follow every changed first choice and its alternatives with both continuation policies."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import g140_bank as bank
import g143_play as play
from g26_eval import encode
from g53_screen import execute
from g65_panel import paired
from g137_rescue import restore
from joyrm.post127 import evaluate
from v8_collect import digest

SRC = Path("results/graph143-diagnostics.json")
STREAMS = range(143910000, 143910016)
POLICIES = ("fit", "joint")


def one(task):
    job, j, old, new = task
    part, h, s, act, sha = job
    if sha:
        p = bank.census.path((part, h, s))
        if digest(p) != sha:
            raise ValueError("changed source")
        g = bank.read(p)["game"]
    else:
        c, e = bank.prev.settings("guard", h, s, False)
        e.update(SPIRE_STREAM=str(bank.STREAM), SPIRE_TRAIL54="1")
        g = json.loads(execute(c, e).stdout)
    trace = g["trace54"]
    kind, _, n = trace[j]
    idx = bank.offset(g, j, True)
    if (
        kind not in (1, 2)
        or old == new
        or idx < 0
        or g["bosses"][str(idx)]["act"] != act
    ):
        raise ValueError("changed menu")
    out = {"key": [h, s, act, j], "old": old, "new": new, "kind": kind, "actions": n}
    for k in POLICIES:
        c, e = play.settings(k, h, s, False)
        vals = []
        for stream in STREAMS:
            reps = []
            for a in range(n):
                prefix = trace[:j] + [[kind, a, n]]
                e.update(
                    SPIRE_STREAM=str(stream),
                    SPIRE_SAMPLE122=str(stream * 1000000007 + s),
                    SPIRE_TRAIL54="1",
                    SPIRE_PREFIX62=encode(prefix),
                )
                x = json.loads(execute(c, e).stdout)
                restore(g, x, idx, j)
                if (
                    x["trace54"][: j + 1] != prefix
                    or x["restart62"] != j + 1
                    or x["retry"]
                    or x["practice"]
                ):
                    raise ValueError("wrong intervention")
                v = evaluate(x["bosses"], idx, x["won"], act)
                reps.append([v[0], v[1], v[7], v[6], int("cap" in x)])
            vals.append(reps)
        values = np.asarray(vals)
        out[k] = {
            "means": values.mean(0).tolist(),
            "delta": (values[:, new] - values[:, old]).mean(0).tolist(),
        }
    print(job[1:4], j, n, flush=True)
    return out


def run(n):
    doc = json.loads(SRC.read_text())
    jobs = {tuple(j[1:4]): j for j in bank.jobs("hold")}
    work = [
        (jobs[tuple(key[:3])], key[3], a, b)
        for t in doc["groups"].values()
        for key, a, b in t["changes"]
    ]
    if not work:
        raise ValueError("no switches")
    with ProcessPoolExecutor(n) as pool:
        rows = list(pool.map(one, work))
    fields = ["clear", "three", "advance", "win", "cap"]
    summary = {}
    for actor in POLICIES:
        groups = {}
        for r in rows:
            groups.setdefault(tuple(r["key"][:2]), []).append(r[actor]["delta"])
        diff = np.array([np.mean(d, axis=0) for d in groups.values()])
        summary[actor] = {k: paired(x) for k, x in zip(fields, diff.T, strict=True)}
    src = [
        SRC,
        "g143_switch.py",
        "g137_rescue.py",
        "joyrm/post127.py",
        "g140_bank.py",
        "g65_panel.py",
    ]
    result = {
        "actors": {k: play.stamp(k) for k in POLICIES},
        "source": {str(f): digest(Path(f)) for f in src},
        "fields": fields,
        "streams": list(STREAMS),
        "summary": summary,
        "rows": rows,
        "branches": sum(r["actions"] for r in rows) * len(STREAMS) * len(POLICIES),
    }
    Path("results/graph143-switch.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
