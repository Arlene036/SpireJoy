"""Recheck changed combat choices on new streams, clustering by opening."""

import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
from unittest.mock import patch

import numpy as np
import torch

import g113_bank as bank
from g26_eval import HEROES, encode
from g26_model import batch
from g65_panel import paired
from g76_train import read_net
from g114_play import ARMS, BASE, folder, stamp
from g114_transfer import RESULT, held
from v8_collect import digest

STREAM = 114370191
REPS = 16
WORK = BASE / "recheck"
select = bank.select
execute = bank.execute
worker = local()


def rerun(c, e):
    if "SPIRE_FORK53" in e:
        e = dict(e, SPIRE_STREAM=str(STREAM))
    return execute(c, e)


def restrict(rows, g, first):
    choices = select(rows, g, first)
    return {k: v for k, v in choices.items() if v[1]["index"] in worker.indices}


def replay(job):
    r, changed = job
    worker.indices = set(changed)
    h, s, files = bank.one(("hold", r))
    result = []
    for idx, sha in files:
        p = WORK / "hold" / f"{s}-{idx}.npz"
        if digest(p) != sha:
            raise ValueError("replay changed")
        with np.load(p, allow_pickle=False) as f:
            j = int(f["index"].item())
            m, a, b = changed[j]
            if any(not np.array_equal(f[k], v) for k, v in m.items()):
                raise ValueError("changed hand")
            y = f["outcome"]
            if y.shape != (REPS, m["n_classes"], 2):
                raise ValueError("missing replays")
            result.append((h, s, j, y, a, b))
    if len(result) != len(changed):
        raise ValueError("missed hand")
    return result


def summary(rows):
    counts = np.zeros(4, dtype=int)
    clear, joy = defaultdict(list), defaultdict(list)
    n = 0
    for _, s, _, y, a, b in rows:
        n += len(y) * y.shape[1]
        left, right = y[:, a, 0], y[:, b, 0]
        counts += np.bincount((left * 2 + right).astype(int), minlength=4)
        clear[s].append(float((right - left).mean()))
        ok = (left == 1) & (right == 1)
        if ok.any():
            joy[s].append(float((y[ok, b, 1] - y[ok, a, 1]).mean()))

    def ci(d):
        return paired([np.mean(v) for v in d.values()]) if d else None

    return {
        "hands": len(rows),
        "openings": len(clear),
        "branches": n,
        "joint": counts.tolist(),
        "clear": ci(clear),
        "joy": ci(joy),
        "joint_openings": len(joy),
        "joint_hands": sum(map(len, joy.values())),
    }


@torch.no_grad()
def report(workers):
    torch.set_num_threads(1)
    actors = ("local", "full")
    nets = [read_net(folder(ARMS[k])).eval() for k in actors]
    changed = defaultdict(dict)
    for h, s, m, _ in held():
        b, e, _, mask = batch([m])
        a, c = [int(net(b, e)[0][mask[0]].argmax()) for net in nets]
        if a != c:
            changed[h, s][m["index"]] = (m, a, c)
    source = bank.load("hold")
    jobs = [
        (r, changed[h, r["opening"]])
        for h in HEROES
        for r in source[h]
        if (h, r["opening"]) in changed
    ]
    if len(jobs) != len(changed):
        raise ValueError("missing opening")
    (WORK / "hold").mkdir(exist_ok=True, parents=True)
    with (
        patch.multiple(bank, BASE=WORK, REPS=REPS, select=restrict, execute=rerun),
        ThreadPoolExecutor(workers) as pool,
    ):
        rows = [row for group in pool.map(replay, jobs) for row in group]
    return {
        "actors": {k: stamp(k)["source"] for k in actors},
        "source": digest(RESULT),
        "stream": STREAM,
        "repeats": REPS,
        "joint_order": ["neither", "full_only", "local_only", "both"],
        "data": [[h, s, j, a, b, y[:, [a, b]].tolist()] for h, s, j, y, a, b in rows],
        "heroes": {h: summary([r for r in rows if r[0] == h]) for h in HEROES},
    }


if __name__ == "__main__":
    result = report(int(sys.argv[1]))
    Path("results/graph114-recheck.json").write_text(encode(result) + "\n")
    print(result["heroes"])
