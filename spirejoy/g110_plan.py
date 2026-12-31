"""Sample legal intervention menus from the same encounters, changing only the reset point."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

import g89_collect as collector
from g26_eval import HEROES, encode
from g109_play import settings, stamp
from g110_bank import BASE, index
from g110_deep import file, read
from v8_collect import digest

PLAN = BASE / "pilot.jsonl"


def ranges(r):
    path = r["best"]
    for j, (start, act, _, idx, room) in enumerate(path["gates"]):
        end = (
            path["gates"][j + 1][0]
            if j + 1 < len(path["gates"])
            else len(path["actions"])
        )
        if room and idx is None:
            raise ValueError("missing battle")
        yield start, end, act, room


def pool(rows, h, act, fight):
    found = []
    for r in rows:
        if r["hero"] != h:
            continue
        a = r["best"]["actions"]
        hits = []
        for start, end, section, room in ranges(r):
            if section != act or bool(room) != fight:
                continue
            slots = [
                i
                for i in range(start, end)
                if i and a[i][0] in ((1, 2) if fight else (10,)) and a[i][2] > 1
            ]
            if len(slots) >= (3 if fight else 1):
                hits.append((room, slots))
        if hits:
            found.append((r, hits))
    return found


def candidates(rows):
    rng = Random(110001)
    out = []
    for h in HEROES:
        for act in [2, 3]:
            source = pool(rows, h, act, True)
            if not source:
                raise ValueError("no reached encounters")
            rng.shuffle(source)
            for j in range(24):
                r, hits = source[j % len(source)]
                # The deepest encounter, then work backwards through the last three.
                room, slots = hits[-1 - (j // len(source)) % min(3, len(hits))]
                menu = rng.sample(slots, 3)
                out.append((h, r["opening"], j, act, room, menu))
    return out


def draft(rows):
    rng = Random(110002)
    out = {}
    for h in HEROES:
        for a in (1, 2, 3):
            source = pool(rows, h, a, False)
            rng.shuffle(source)
            if not source:
                raise ValueError("no reward menu")
            for j in range(24):
                r, hits = source[(j + 3 * a) % len(source)]
                ix = rng.choice([m for _, v in hits for m in v])
                out[h, j, a] = (r["opening"], ix)
    return out


def sampler(_, h, s, stream, *args):
    c, e = settings("control", h, s, False)
    e["SPIRE_STREAM"] = str(stream)
    return c, e


def pilot(job):
    h, s, _j, _act, _room, at, cut, stream = job
    _meta, seq = collector.collect(
        (BASE, h, s, stream, cut, "1,2", "late", "block", "unit")
    )
    r = seq[0]
    vals = [b["streams"][0] for b in r["branches"]]
    if not r["is_combat"] or r["index"] != at or r["n_classes"] != len(vals):
        raise ValueError("wrong menu")
    return [[u["won"], u["next_clear"], u["local"]] for u in vals]


def consistency(trials):
    if len(trials) != 2 or len(trials[0]) != len(trials[1]) or len(trials[0]) < 2:
        raise ValueError("incomplete comparison")
    if any(v[1] is None for a in trials for v in a):
        return (-1, -1, -1)
    a = np.array(trials, float)
    if (
        a.shape != (2, len(trials[0]), 3)
        or not np.isfinite(a).all()
        or a.min() < 0
        or a.max() > 1
    ):
        raise ValueError("invalid outcome")
    # At least one action pair with the same direction on both auxiliary streams.
    d = a[:, :, None, :] - a[:, None, :, :]
    stable = np.where(d[0] * d[1] > 0, np.minimum(abs(d[0]), abs(d[1])), 0)
    return tuple(stable.max((0, 1)).tolist())


def winner(menus):
    # Shuffled before intervention. Preserve the random menu when all scores tie.
    if len(menus) != 3:
        raise ValueError("missing menu")
    return max(range(3), key=lambda j: consistency(menus[j]))


def tasks(rows):
    paths = {r["opening"]: r["best"]["actions"] for r in rows}
    jobs = []
    for h, s, j, act, room, menu in candidates(rows):
        for at in menu:
            for _ in range(2):
                jobs.append(
                    (h, s, j, act, room, at, paths[s][:at], 110200000 + len(jobs))
                )
    return jobs


def proof():
    return [PLAN, index(False), file(False), "g110_deep.py", "g110_plan.py"]


def lock():
    return {
        "actor": stamp("control"),
        "sources": {str(p): digest(Path(p)) for p in proof()[1:]},
    }


def inspect(rows):
    raw, *vals = map(json.loads, PLAN.read_text().splitlines())
    if raw != lock() or len(vals) != 6 * len(candidates(rows)):
        raise ValueError("wrong pilot data")
    for job, v in zip(tasks(rows), vals, strict=True):
        if list(job[:6]) + [job[-1]] != v[:-1]:
            raise ValueError("changed ordering")
    out = {}
    for idx, (h, s, j, act, room, menu) in enumerate(candidates(rows)):
        v = vals[6 * idx : 6 * idx + 6]
        results = [[r[-1] for r in v[b : b + 2]] for b in (0, 2, 4)]
        chosen = winner(results)
        out[h, j, act] = (s, menu[0], menu[chosen], results, chosen, room)
    return out


def inject(plan, k):
    rows = read(False)
    picks = draft(rows)
    probes = inspect(rows)
    paths = {r["opening"]: r["best"]["actions"] for r in rows}
    for j, group in enumerate(plan[104:]):
        for x in group:
            h, _, phase, cut, _ = x
            if not cut:
                continue
            if phase in ("lead1", "lead2"):
                s, a, b, *_ = probes[h, j, int(phase[-1]) + 1]
                pos = a if k == "local" else b
            else:
                s, pos = picks[h, j, {"early": 1, "middle": 2, "late": 3}[phase]]
            x[1], x[3] = s, paths[s][:pos]


def main(n):
    rows = read(False)
    jobs = tasks(rows)
    tmp = PLAN.with_suffix(".partial")
    if not PLAN.exists():
        if not tmp.exists():
            tmp.write_text(encode(lock()) + "\n")
        src, *done = map(json.loads, tmp.read_text().splitlines())
        if src != lock():
            raise ValueError("different source")
        with (
            patch.object(collector, "configured", sampler),
            ThreadPoolExecutor(n) as p,
            tmp.open("a") as f,
        ):
            for i, res in enumerate(p.map(pilot, jobs[len(done) :]), len(done)):
                print(encode([*jobs[i][:6], jobs[i][-1], res]), file=f, flush=True)
                if i % 48 == 47:
                    print(i + 1, flush=True)
        tmp.replace(PLAN)
    v = inspect(rows)
    print(Counter(x[4] for x in v.values()))


if __name__ == "__main__":
    main(int(sys.argv[1]))
