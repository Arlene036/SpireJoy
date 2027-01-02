"""Cross-fit action quality under search-assisted and unaided combat policies."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

import g140_bank as bank
import g144_play as play
from g26_eval import encode
from g53_screen import execute
from g56_policy import offset
from g65_panel import paired
from g137_rescue import restore
from joyrm.post127 import evaluate
from v8_collect import digest

SRC = Path("runs/g143/ending.json")
STREAMS = range(144910000, 144910008)
POLICIES = ("assisted", "network")
FIELDS = ["q", "clear", "three", "advance", "win", "cap"]


def choice(q):
    mask = q >= q.max() - 1e-10
    return mask / mask.sum()


def evaluate_roots(grid, cheap):
    result = {}
    train, test = (
        {k: x[:4].mean(0) for k, x in grid.items()},
        grid["assisted"][4:].mean(0),
    )
    choices = {k: choice(x[:, 0]) for k, x in train.items()}
    choices["probe"] = choice(cheap)
    for k, w in choices.items():
        result[k] = (w @ test).tolist()
    result["disagree"] = float(abs(choices["network"] - choices["assisted"]).sum() / 2)
    return result


def one(task):
    job, j, cheap = task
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
        or n != len(cheap)
        or idx < 0
        or g["bosses"][str(idx)]["act"] != act
    ):
        raise ValueError("changed menu")
    out = {"key": [h, s, act, j], "kind": kind, "actions": n}
    grid = {}
    for k in POLICIES:
        c, e = play.settings("joint", h, s, False)
        if k == "network":
            e["SPIRE_BLIND51"] = "0," + e["SPIRE_BLIND51"].split(",", 1)[1]
        vals = []
        for stream in STREAMS[:4] if k == "network" else STREAMS:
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
                if k == "network" and x["probes51"]:
                    raise ValueError("search on raw continuation")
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

        grid[k] = values
    out.update(evaluate_roots(grid, cheap))
    print(h, s, act, j, n, flush=True)
    return out


def run(n):
    jobs = {tuple(j[1:4]): j for j in bank.jobs("hold")}
    pools = defaultdict(list)
    for key, _, _, scores in json.loads(SRC.read_text()):
        h, s, act, j = key
        job = jobs[h, s, act]
        m = next(m for m in bank.read(bank.path(job))["menus"] if m["index"] == j)
        if m["role"] not in ("play", "prompt") or s in play.TEST:
            raise ValueError("overlap")
        pools[(h, act, m["role"])].append((job, j, offset(scores)))
    rng = Random(14407)
    tasks = []
    used = set()
    for key in sorted(pools, key=lambda k: -k[1]):
        pool = sorted(pools[key], key=lambda t: t[0][2])
        rng.shuffle(pool)
        included = 0
        for job, j, v in pool:
            if (job[1], job[2]) in used:
                continue
            used.add((job[1], job[2]))
            tasks.append((job, j, v))
            included += 1
            if included == 6:
                break
    with ProcessPoolExecutor(n) as group:
        rows = list(group.map(one, tasks))
    source = [
        SRC,
        bank.mark("hold"),
        "g144_suffix.py",
        "g144_play.py",
        "g137_rescue.py",
        "joyrm/post127.py",
        "g140_bank.py",
        "g65_panel.py",
        "g56_policy.py",
    ]
    result = {
        "actors": {"joint": play.stamp("joint")},
        "source": {str(f): digest(Path(f)) for f in source},
        "fields": FIELDS,
        "streams": list(STREAMS),
        "rows": rows,
        "branches": sum(r["actions"] for r in rows) * 12,
        "summary": {},
    }
    for k, subset in [
        ("all", rows),
        ("Ironclad", [r for r in rows if r["key"][0] == "Ironclad"]),
        ("Silent", [r for r in rows if r["key"][0] == "Silent"]),
    ]:
        totals = {
            "menus": len(subset),
            "disagree": sum(r["disagree"] > 1e-9 for r in subset),
        }
        for a, b in [
            ("network", "assisted"),
            ("network", "probe"),
            ("assisted", "probe"),
        ]:
            diff = np.array([np.asarray(r[a]) - r[b] for r in subset])
            totals[a + "-" + b] = {
                field: paired(d) for field, d in zip(FIELDS, diff.T, strict=True)
            }
        result["summary"][k] = totals
    print(result["summary"]["all"])
    Path("results/graph144-suffix.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
