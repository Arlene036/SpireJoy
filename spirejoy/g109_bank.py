"""Independent openings. Branch on the same early combat menu, including non-play actions."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

import g100_bank as sim
from g26_eval import HEROES, encode
from g53_screen import execute
from g106_bank import source, teacher
from v8_collect import digest

BASE = Path("runs/g109")
DIR = BASE / "bank"
INDEX = DIR / "train.jsonl"
START = 265100000
TEST = [v + i for v in (266100000, 266300000, 266500000, 266700000) for i in range(250)]
N = 128
GROUPS = [(h, a) for h in HEROES for a in (1, 2)]


def settings(_, hero, s, audit):
    if audit:
        raise ValueError("wrong collection mode")
    return teacher(hero, s, s + 15109, [])


def proposal(job):
    h, s = job
    c, e = settings(None, h, s, False)
    g = json.loads(execute(c, e).stdout)
    if g["practice"] or g["retry"] or g["restart62"] or len(g["trace54"]) != g["end"]:
        raise ValueError("not natural")
    choices = {1: [], 2: []}
    for j, idx, turn, dt, a, values, *_ in g["probes51"]:
        room = g["bosses"][str(idx)]["room"]
        if (
            a in choices
            and (a == 2 or room == "boss")
            and dt in (1, 2)
            and turn <= 3
            and len(values[0]) >= 2
        ):
            choices[a].append((j, room))
    return h, s, choices, g["trace54"]


def lock():
    return {
        "code": digest(Path(__file__)),
        "sweep": digest(Path("g100_bank.py")),
        "teacher": source(False),
        "streams": sim.REPS,
    }


def collect(job):
    p = sim.path(job)
    sig = p.with_suffix(".proof")
    if not sig.exists():
        sig.write_text(sim.collect(job))
    if digest(p) != sig.read_text():
        raise ValueError("cache drift")
    return sig.read_text()


def create(workers):
    DIR.mkdir(parents=True, exist_ok=True)
    freeze = DIR / "lock.json"
    head = lock()
    if freeze.exists() and json.loads(freeze.read_text()) != head:
        raise ValueError("different sources")
    freeze.write_text(encode(head))
    tasks = DIR / "jobs.json"
    if not tasks.exists():
        with ThreadPoolExecutor(workers) as pool:
            groups = {group: [] for group in GROUPS}
            for i in range(0, 20000, 32):
                todo = [
                    (h, START + 2 * (i + v) + t)
                    for v in range(32)
                    for t, h in enumerate(HEROES)
                    if any(len(groups[h, a]) < N for a in (1, 2))
                ]
                for h, s, opts, trace in pool.map(proposal, todo):
                    for a in (1, 2):
                        if len(groups[h, a]) < N and opts[a]:
                            j, room = Random(s).choice(opts[a])
                            groups[h, a].append([room, h, s, a, 1, trace[:j]])
                            break
                if i % 160 == 0:
                    print(i + 32, [len(v) for v in groups.values()], flush=True)
                if all(len(v) == N for v in groups.values()):
                    break
            if not all(len(v) == N for v in groups.values()):
                raise ValueError("not enough natural continuations")
            tasks.write_text(
                encode([x for row in zip(*groups.values(), strict=True) for x in row])
            )
    jobs = json.loads(tasks.read_text())
    with (
        patch.multiple(sim, FOLDER=DIR, settings=settings),
        ThreadPoolExecutor(workers) as pool,
        INDEX.with_suffix(".tmp").open("w") as f,
    ):
        print(encode(head), file=f)
        for i, (j, sig) in enumerate(
            zip(jobs, pool.map(collect, jobs), strict=True), 1
        ):
            print(encode([j, sig]), file=f, flush=True)
            if i % 32 == 0:
                print(i, flush=True)
    INDEX.with_suffix(".tmp").replace(INDEX)


def read():
    header, *entries = map(json.loads, INDEX.read_text().splitlines())
    if header != lock() or len(entries) != N * len(GROUPS):
        raise ValueError("wrong bank")
    data = []
    seen = set()
    with patch.object(sim, "FOLDER", DIR):
        for i, (job, sig) in enumerate(entries):
            room, h, s, a, t, cut = job
            p = sim.path(job)
            if (
                (h, a) != GROUPS[i % len(GROUPS)]
                or s in seen
                or s in TEST
                or not START <= s < START + 40000
                or digest(p) != sig
                or t != 1
            ):
                raise ValueError("split or source changed")
            seen.add(s)
            with np.load(p, allow_pickle=False) as z:
                r = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
            if (
                r["returns"].shape != (3, r["n_classes"], 7)
                or not r["is_combat"]
                or r["index"] != len(cut)
            ):
                raise ValueError("different fork shape")
            data.append(dict(r, hero=h, opening=s, room=room, act=a))
    return data


if __name__ == "__main__":
    if not INDEX.exists():
        create(int(sys.argv[1]))
    print(len(read()))
