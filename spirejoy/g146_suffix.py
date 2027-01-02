"""Replay all legal moves at every held-out main top change with both continuation policies."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import g140_bank as bank
import g146_play as play
from g26_eval import encode
from g53_screen import execute
from g65_panel import paired
from g137_rescue import restore
from joyrm.post127 import evaluate
from v8_collect import digest

SRC = Path("results/graph146-diagnostics.json")
STREAMS = range(146910000, 146910004)
POLICIES = ("parent", "joint")
FIELDS = ["q", "clear", "three", "advance", "win", "cap"]


def one(task):
    job, j, parent, joint, n_actions = task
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
    idx = bank.offset(g, j, kind != 10)
    if (
        kind not in (1, 2, 10)
        or n != n_actions
        or parent == joint
        or not (0 <= parent < n and 0 <= joint < n)
        or idx < 0
        or (kind != 10 and g["bosses"][str(idx)]["act"] != act)
    ):
        raise ValueError("changed menu")
    out = {"key": [h, s, act, j], "kind": kind, "actions": n}
    out.update(old=parent, new=joint)
    for k in POLICIES:
        c, e = play.settings(k, h, s, False)
        if kind == 10:
            original = next(t[:3] for t in g["picks"] if t[4] == j)
            untouched = json.loads(
                execute(
                    c, dict(e, SPIRE_PREFIX62=encode(trace[:j]), SPIRE_TRAIL54="1")
                ).stdout
            )
            if next(t[:3] for t in untouched["picks"] if t[4] == j) != original:
                raise ValueError("draft drift")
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
                if kind == 10:
                    if any(
                        g["bosses"][str(i)] != x["bosses"][str(i)] for i in range(idx)
                    ):
                        raise ValueError("draft history drift")
                else:
                    restore(g, x, idx, j)
                if (
                    x["trace54"][: j + 1] != prefix
                    or x["restart62"] != j + 1
                    or x["retry"]
                    or x["practice"]
                ):
                    raise ValueError("wrong intervention")
                v = evaluate(x["bosses"], idx, x["won"], act)
                q = (
                    0.2 * (0.4 * v[0] + 0.6 * v[3])
                    + 0.45 * (0.4 * v[1] + 0.6 * v[4])
                    + 0.20 * v[7]
                    + 0.15 * v[6]
                )
                reps.append([q, v[0], v[1], v[7], v[6], int("cap" in x)])
            vals.append(reps)
        values = np.asarray(vals)

        if values.shape != (len(STREAMS), n, len(FIELDS)):
            raise ValueError("missing action")
        out[k] = values.mean(0).tolist()

    print(h, s, act, j, n, flush=True)
    return out


def run(n):
    jobs = {tuple(j[1:4]): j for j in bank.jobs("hold")}
    tasks = []
    info = json.loads(SRC.read_text())
    for key, group in info["groups"].items():
        for (h, s, act, j), old, new in group["changes"]:
            job = jobs[h, s, act]
            m = next(m for m in bank.read(bank.path(job))["menus"] if m["index"] == j)
            if key != h + "/" + m["role"] or s in play.TEST:
                raise ValueError("invalid replay")
            tasks.append((job, j, old, new, len(m["values"][0])))
    if not tasks or len({(job[1], job[2], j) for job, j, *_ in tasks}) != len(tasks):
        raise ValueError("unpaired states")
    with ProcessPoolExecutor(n) as group:
        rows = list(group.map(one, tasks))
    source = [
        SRC,
        bank.mark("hold"),
        "g146_suffix.py",
        "g146_play.py",
        "g137_rescue.py",
        "joyrm/post127.py",
        "g140_bank.py",
        "g65_panel.py",
    ]
    result = {
        "actors": {k: play.stamp(k) for k in POLICIES},
        "source": {str(f): digest(Path(f)) for f in source},
        "fields": FIELDS,
        "streams": list(STREAMS),
        "rows": rows,
        "branches": sum(r["actions"] for r in rows) * len(STREAMS) * len(POLICIES),
        "summary": {},
    }
    for hero in ["all", "Ironclad", "Silent"]:
        for role in [0, 1, 2, 10, 12]:
            subset = [
                r
                for r in rows
                if (hero == "all" or r["key"][0] == hero)
                and (
                    not role
                    or r["kind"] == role
                    or (role == 12 and r["kind"] in (1, 2))
                )
            ]
            if not subset:
                continue
            # Cluster repeated menus within (hero,opening). Matched first choices and suffixes.
            diffs = defaultdict(list)
            for r in subset:
                old, new = [np.array(r[k]) for k in POLICIES]
                a, b = r["old"], r["new"]
                diffs[tuple(r["key"][:2])].append(
                    [old[b] - old[a], new[b] - new[a], new[b] - old[b], new[b] - old[a]]
                )
            x = np.array([np.mean(v, axis=0) for v in diffs.values()])
            stats = {"roots": len(subset), "openings": len(x)}
            for name, delta in zip(
                ["old_suffix", "new_suffix", "suffix_only", "combined"],
                x.transpose(1, 2, 0),
                strict=True,
            ):
                stats[name] = {f: paired(d) for f, d in zip(FIELDS, delta, strict=True)}
            result["summary"][hero + "/" + str(role)] = stats
    print(result["branches"], result["summary"]["all/0"]["combined"]["q"])
    Path("results/graph146-suffix.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
