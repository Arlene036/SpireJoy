"""Paired legal actions at a play and all its immediate multi-choice children."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

import g133_play as prev
from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g56_policy import offset as adjust
from g119_bank import context
from g128_data import freeze
from g131_open import guard, read, save
from joyrm.post127 import evaluate
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g134")
ROOT = BASE / "bank"
REPS = 4
PARTS = {"train": range(320100000, 320100384), "hold": range(320400000, 320400128)}
INDEX = ROOT / "index.json"


def source():
    return {
        "actor": prev.stamp("guard"),
        "files": {
            str(p): digest(Path(p))
            for p in (
                "g134_bank.py",
                "g119_bank.py",
                "g131_open.py",
                "g55_bank.py",
                "g56_policy.py",
                "g128_data.py",
                "v9_data.py",
                "joyrm/post127.py",
                "joyrm/settled30.py",
                prev.BIN,
            )
        },
    }


def jobs():
    return [(part, h, s) for part, ids in PARTS.items() for s in ids for h in HEROES]


def path(job):
    part, h, s = job
    return ROOT / f"{part}-{h}-{s}.z"


def locate(g, s):
    trail = g["trace54"]
    rng = Random(s ^ 134)
    combat = [i for i, t in enumerate(trail) if t[0] == 1 and t[2] > 1]
    choices = [
        i
        for i in combat
        if i + 1 < len(trail) and trail[i + 1][0] == 2 and trail[i + 1][2] > 1
    ]
    draft = [i for i, t in enumerate(trail) if t[0] == 10 and t[2] > 1]
    return {
        tag: rng.choice(ids)
        for tag, ids in (("combat", choices or combat), ("draft", draft))
        if ids
    }


def outcome(x, idx, act):
    v = evaluate(x["bosses"], idx, x["won"], act)
    b = x["bosses"].get(str(idx))
    return [*v, scalar(credit(b, limit=window(b, True))[0]) if b else 0.0]


def sweep(c, e, cut, kind, n, idx, g, original):
    j = len(cut)
    env = dict(
        e,
        SPIRE_FORK53=str(kind),
        SPIRE_REPS53=str(REPS + 1),
        SPIRE_PREFIX62=encode(cut),
    )
    cmd = c.copy()
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "moves"
        cmd[5:7] = ["sweep", p, str(j)]
        base, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        row = next(v for v in decode(p) if v["index"] == j)
    a = row["a"]
    act = arms[0]["fork"][1]
    if (
        base["trace54"][:j] != cut
        or base["restart62"] != j
        or base["trace54"][j] != [kind, a, n]
        or row["dtype"] != kind
        or not row["sample"]
        or row["n_classes"] != n
        or [x["fork"] for x in arms]
        != [[j, act, r, i, n] for r in range(REPS + 1) for i in range(n)]
        or any(arms[a][k] != base[k] for k in ("won", "floor", "deck", "bosses"))
        or any(x["practice"] or x["retry"] or x["restart62"] for x in arms)
        or any(
            x["bosses"][str(t)] != g["bosses"][str(t)] for t in range(idx) for x in arms
        )
    ):
        raise ValueError("bad fork or prefix")
    if kind == 10:
        if next(t[:3] for t in base["picks"] if t[4] == j) != next(
            t[:3] for t in g["picks"] if t[4] == j
        ):
            raise ValueError("draft changed")
        row["edge"], _ = context(base, row)
    else:
        probe = next(x for x in base["probes51"] if x[0] == j)
        if (
            probe[:5] != [j, idx, original[2], kind, act]
            or probe[5:] != original[5:]
            or not row["is_combat"]
        ):
            raise ValueError("changed search or combat")
        row["edge"] = np.zeros((n, 10), np.float32)
        row["edge"][:, 0] = adjust(probe[5])
    # Replicate zero only checks replay and identifies the next menu.
    children = {}
    if kind == 1:
        for i, x in enumerate(arms[:n]):
            t = x["trace54"][:1]
            if t and t[0][0] == 2 and t[0][2] > 1:
                follow = x["probes51"][0]
                if follow[0] != j + 1 or follow[1] != idx:
                    raise ValueError("not immediate")
                children[i] = (t[0][2], follow)
    caps = sum("cap" in x for x in arms)
    vs = [outcome(x, idx, act) for x in arms[n:]] if not caps else []
    return {
        "act": act,
        "row": freeze(row),
        "caps": caps,
        "values": [vs[i : i + n] for i in range(0, len(vs), n)],
    }, children


def collect(job):
    _, h, s = job
    c, e = prev.settings("guard", h, s, False)
    e.update(SPIRE_STREAM="134000000", SPIRE_TRAIL54="1")
    g = json.loads(execute(c, e).stdout)
    if g["practice"] or g["retry"] or g["restart62"] or g["end"] != len(g["trace54"]):
        raise ValueError("not natural")
    menus = {}
    stats = Counter(openings=1)
    for tag, j in locate(g, s).items():
        kind, _, n = g["trace54"][j]
        idx = offset(g, j, kind == 1)
        cut = g["trace54"][:j]
        orig = next((t for t in g["probes51"] if t[0] == j), None)
        main, kids = sweep(c, e, cut, kind, n, idx, g, orig)
        main["children"] = {}
        stats[tag + "_actions"] += n
        caps = main["caps"]
        for a, (m, obs) in kids.items():
            child, _ = sweep(c, e, cut + [[kind, a, n]], 2, m, idx, g, obs)
            if child["act"] != main["act"]:
                raise ValueError("changed act")
            main["children"][str(a)] = child
            caps += child["caps"]
            stats["child_actions"] += m
        if caps:
            stats["excluded"] += 1
            continue
        stats[tag] += 1
        stats[tag + "_act" + str(main["act"])] += 1
        stats["nested"] += int(bool(kids))
        stats["children"] += len(kids)
        menus[tag] = main
    return {"job": job, "menus": menus, "stats": stats}


def one(job):
    p = path(job)
    if not p.exists():
        save(p, collect(job))
    d = read(p)
    if tuple(d["job"]) != job:
        raise ValueError("wrong origin")
    return digest(p), d["stats"]


def main(n):
    src = source()
    guard(ROOT, src)
    counts = defaultdict(Counter)
    records = []
    with ProcessPoolExecutor(n) as pool:
        for job, (sha, stats) in zip(jobs(), pool.map(one, jobs()), strict=True):
            counts["/".join(job[:2])].update(stats)
            records.append(sha)
            if len(records) % 32 == 0:
                print(len(records), len(jobs()), flush=True)
    doc = {"source": src, "hashes": records, "counts": counts}
    if src != source() or (INDEX.exists() and json.loads(INDEX.read_text()) != doc):
        raise ValueError("drift")
    INDEX.write_text(encode(doc) + "\n")
    print(encode(counts))


if __name__ == "__main__":
    main(int(sys.argv[1]))
