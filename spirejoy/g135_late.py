"""Can a new policy stream find a terminal win on the late training prefixes?

Exploratory only. This script cannot write to any training or test directory.
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import g135_bank as bank
import g135_play as play
from g26_eval import encode
from g53_screen import execute
from g128_data import thaw
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

ACTORS = ("guard", "random", "first")
STREAMS = range(135700000, 135700032)
START = 134000000


def run(k, h, s, stream, prefix, row=None):
    cmd, env = play.settings(k, h, s, False)
    env.update(SPIRE_STREAM=str(stream), SPIRE_TRAIL54="1")
    if prefix:
        env["SPIRE_PREFIX62"] = encode(prefix)
    if row is None:
        g = json.loads(execute(cmd, env).stdout)
    else:
        with TemporaryDirectory() as tmp:
            dst = Path(tmp) / "trace"
            cmd = cmd.copy()
            cmd[5:7] = ["trace-cal", dst]
            g = json.loads(execute(cmd, env).stdout)
            obs = next(x for x in decode(dst) if x["index"] == len(prefix))
            for field in (
                "cat",
                "cont",
                "sec",
                "cls_kind",
                "cls_tok",
                "tok_flags",
                "pool_tok",
                "pool_vid",
                "pool_w",
                "n_classes",
                "dtype",
            ):
                if not np.array_equal(row[field], obs[field]):
                    raise ValueError(("different input", field))
    if (
        g["retry"]
        or g["practice"]
        or g["restart62"] != len(prefix)
        or g["trace54"][: len(prefix)] != prefix
        or "cap" in g
    ):
        raise ValueError(("replay mismatch", h, s, k, stream))
    return g


def probe(g, i):
    return next(t for t in g["probes51"] if t[0] == i)


def record(job):
    _, h, s = job
    late = [
        b
        for b in bank.read(bank.path(job))["branches"]
        if b["menus"] and b["menus"][-1]["act"] == 3
    ]
    if not late:
        return []
    g = run("guard", h, s, START, [])
    j = bank.prior.locate(g, s)["draft"]
    choices = g["trace54"][j][2]
    states = []
    for b in late:
        menu = b["menus"][-1]
        cut = g["trace54"][:j] + [[10, b["option"], choices]]
        trial = run("guard", h, s, START, cut)
        i = thaw(menu["row"])["index"]
        pre = trial["trace54"][:i]
        ref = probe(trial, i)
        if (
            ref[1] != menu["battle"]
            or trial["bosses"][str(ref[1])]["act"] != 3
            or trial["trace54"][i][::2] != [1, len(menu["values"][0])]
        ):
            raise ValueError("wrong training prefix")
        # Restart resets policy draws. Check reproducibility at an identical
        # boundary and compare the menu, not the suffix, across boundaries.
        row = thaw(menu["row"])
        control = run("guard", h, s, START, pre, row)
        same = run("guard", h, s, START, pre, row)
        if any(
            control[k] != same[k] for k in ("deck", "bosses", "won", "trace54", "floor")
        ):
            raise ValueError("unchanged stream failed")
        past = {k: x for k, x in trial["bosses"].items() if int(k) < ref[1]}
        states.append(
            (
                h,
                s,
                b["option"],
                pre,
                past,
                ref[1],
                row,
                trial["trace54"] != same["trace54"],
            )
        )
    return states


def repeat(task):
    state, k = task
    h, s, action, prefix, past, idx, row, changed = state
    c = Counter()
    variants = set()
    for stream in STREAMS:
        g = run(k, h, s, stream, prefix, row)
        i = len(prefix)
        if (
            any(g["bosses"][j] != x for j, x in past.items())
            or probe(g, i)[1] != idx
            or g["bosses"][str(idx)]["act"] != 3
        ):
            raise ValueError("different fight")
        variants.add(encode(g["trace54"][i:]))
        bosses = [
            v for v in g["bosses"].values() if v["act"] == 3 and v["room"] == "boss"
        ]
        c.update(
            trials=1,
            fight_won=int(g["bosses"][str(idx)]["cleared"]),
            boss_seen=int(bool(bosses)),
            boss_won=int(any(x["cleared"] for x in bosses)),
            win=int(g["won"]),
            joy_win=int(g["won"] and evaluate(g, full=True)["joy"] >= 0.70),
        )
    return {
        "hero": h,
        "opening": s,
        "option": action,
        "actor": k,
        "prefix": sha256(encode(prefix).encode()).hexdigest(),
        "paths": len(variants),
        "boundary_changed_suffix": changed,
        "counts": c,
    }


def main(n):
    train = json.loads(Path("results/graph135-training.json").read_text())
    from_bank = Path("runs/g135/bank/train-index.json")
    if train["inputs"]["files"][str(from_bank)] != digest(from_bank):
        raise ValueError("training index changed")
    jobs = [j for j in bank.jobs() if j[0] == "train"]
    for j, sha in zip(jobs, json.loads(from_bank.read_text())["hashes"], strict=True):
        if j[2] in play.TEST or digest(bank.path(j)) != sha:
            raise ValueError("training split changed")
    with ProcessPoolExecutor(n) as pool:
        states = [r for group in pool.map(record, jobs, chunksize=8) for r in group]
        if len(states) != sum(v["first_act3"] for v in train["counts"].values()):
            raise ValueError("incomplete coverage")
        print(len(states), "verified training prefixes")
        rows = list(pool.map(repeat, [(r, k) for r in states for k in ACTORS]))
    totals = {}
    for h in ("Ironclad", "Silent"):
        totals[h] = {}
        for k in ACTORS:
            data = [x for x in rows if x["hero"] == h and x["actor"] == k]
            total = Counter(
                openings=len({x["opening"] for x in data}), branches=len(data)
            )
            for d in data:
                total.update(d["counts"])
            totals[h][k] = total
            print(h, k, total)
    result = {
        "actors": {k: play.stamp(k) for k in ACTORS},
        "training": digest(Path("results/graph135-training.json")),
        "streams": list(STREAMS),
        "totals": totals,
        "branches": rows,
    }
    Path("results/graph135-late.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
