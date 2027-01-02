"""Post-hoc check of menus containing an undefeated action, with fresh policies."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g135_late as late
import g136_bank as bank
import g136_confirm as cf
import g136_play as play
from g26_eval import encode
from joyrm.settled30 import evaluate
from v8_collect import digest

STREAMS = range(136980000, 136980016)
KEYS = ("guard", "reverse", "shuffle", "soft", "reverse_half")
OUT = Path("results/graph136-boundary.json")


def selected(records):
    groups = defaultdict(list)
    for r in records["cases"]:
        groups[r["hero"], r["opening"], r["index"]].append(r)
    return {
        k: v
        for k, v in groups.items()
        if v[0]["role"] == "combat"
        and max(len(r["wins"]) for r in v) == len(records["streams"])
    }


def run(job):
    h, s, i, k, a, idx = job
    g = bank.read(bank.natural.path(("hold", h, s)))["game"]
    prefix = g["trace54"][:i]
    if a is not None:
        prefix.append([1, a, g["trace54"][i][2]])
    paths = set()
    count = Counter()
    actions = Counter()
    scores = []
    with patch.object(late, "play", play):
        for stream in STREAMS:
            r = late.run(k, h, s, stream, prefix)
            if any(r["bosses"][str(j)] != g["bosses"][str(j)] for j in range(idx)):
                raise ValueError("changed fight")
            if r["trace54"][i][::2] != g["trace54"][i][::2]:
                raise ValueError("changed options")
            paths.add(sha256(encode(r["trace54"][i:]).encode()).hexdigest())
            actions[str(r["trace54"][i][1])] += 1
            won = r["won"]
            if won:
                scores.append(evaluate(r, full=True)["joy"])
            count.update(n=1, clear=int(r["bosses"][str(idx)]["cleared"]), win=int(won))
    return {
        "hero": h,
        "opening": s,
        "index": i,
        "key": k,
        "option": a,
        "counts": count,
        "paths": len(paths),
        "actions": actions,
        "joy": scores,
    }


def main(n):
    torch.set_num_threads(1)
    if set(STREAMS) & set(cf.STREAMS):
        raise ValueError("stream collision")
    m = selected(json.loads(cf.OUT.read_text()))
    data = cf.cases()
    tasks = []
    probs = []
    for key, rows in m.items():
        h, s, i = key
        t = data[key]
        d = t["dist"]
        if len(rows) != len(t["p"]) or sorted(x["option"] for x in rows) != list(
            range(len(rows))
        ):
            raise ValueError("incomplete controls")
        g = bank.read(bank.natural.path(("hold", h, s)))["game"]
        idx = late.probe(g, i)[1]
        for x in rows:
            a = x["option"]
            if not np.isclose(
                d["reverse"][a], x["prob"]["reverse"], rtol=1e-5, atol=1e-15
            ):
                raise ValueError("probability drift")
            probs.append(
                {
                    "index": i,
                    "hero": h,
                    "opening": s,
                    "option": a,
                    "kind": x["kind"],
                    "entity": x["entity"],
                    "prob": {k: float(d[k][a]) for k in (*KEYS, "reverse0")},
                }
            )
        for k in KEYS:
            tasks.extend((*key, k, a, idx) for a in [None, *range(len(rows))])
    with ProcessPoolExecutor(n) as pool:
        result = []
        for x in pool.map(run, tasks):
            result.append(x)
            print(
                x["index"], x["key"], x["option"], x["counts"], x["paths"], flush=True
            )
    report = {
        "actors": {k: play.stamp(k) for k in KEYS},
        "source": {
            str(p): digest(Path(p))
            for p in (
                "g136_boundary.py",
                "g136_confirm.py",
                "g136_play.py",
                "g135_late.py",
                "joyrm/settled30.py",
                cf.OUT,
            )
        },
        "streams": list(STREAMS),
        "probs": probs,
        "replays": result,
    }
    if OUT.exists() and json.loads(OUT.read_text()) != report:
        raise ValueError("different replay")
    OUT.write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
