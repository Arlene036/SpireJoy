"""Audit every alternative and attach terminal-only outcomes to factual menus.

Only the first TRAIN_REPS enter the counterfactual objective. The extra stream
gets a separate file for a post-fit diagnostic. No sibling prefix is duplicated.
"""

import argparse
import json

import numpy as np

from flux_observe import original
from flux_reward import possible
from junction_collect import OUT, PROGRAM, ROOT, TRAIN_REPS, TRIALS, validate
from loom_reward import Loom
from prism_cache import stream
from prism_forks import audit_trajectory
from relay_cache import paths, wait_for
from span_data import unpack
from v9_collect import digest, read
from v9_data import decode
from weave_reward import observe, terminal

FIT = ROOT / "menus.json"
CHECK = ROOT / "recheck.json"


def targets(branch, rule):
    """Read once, then strip passive tracing before evaluating the fixed score."""
    extended = branch["won"] and any(map(possible, branch["bosses"].values()))
    activity, _ = observe(branch, extended)
    g = original(branch)
    score = rule.base.target(g)
    return [
        float(g["won"]),
        terminal(rule.terms(g), activity),
        score,
        float(score >= rule.base.reference["cut"]),
    ]


def audit(key, idx, timeout=0):
    role, seed = key.split("-")
    seed = int(seed)
    path = OUT / (key + ".gz")
    wait_for(path, timeout)
    logs, block = paths("binary", role, seed)
    main, *children = read(path)
    (parent,) = read(logs[0])
    if original(main) != parent:
        raise ValueError("factual trajectory changed")
    for p in logs[1:]:
        with (OUT / p.name).open("rb") as f:
            if f.read(p.stat().st_size) != p.read_bytes():
                raise ValueError("different decision tensors")
    ((act, _, opts, chosen, _),) = [p for p in parent["picks"] if p[-1] == idx]
    n = len(opts)
    if n < 2 or len(children) != n * TRIALS:
        raise ValueError("missing alternatives")
    with np.load(block, allow_pickle=False) as d:
        (ix,) = np.flatnonzero(d["idx"] == idx)
        size = len(d["idx"])
        if (
            d["route"][ix] != 0
            or d["action"][ix] != chosen
            or d["n"][ix] != n
            or d["temp"][ix] != 2.5
        ):
            raise ValueError("not the requested card decision")
    rng = seed ^ (0x9ABA60F if role == "Silent" else 0x1EDC344)
    flows = stream(rng ^ 0x41ED7AC5)
    rows = iter(decode(path.with_suffix(".bin")))
    audit_trajectory(parent, rows, rng)
    end = parent["end"]
    table = []
    rule = Loom(role)
    for rep in range(TRIALS):
        state = next(flows)
        group = []
        for a in range(n):
            b = children[rep * n + a]
            if b["fork"] != [idx, act, rep, a, n] or b["start"] != end:
                raise ValueError("inconsistent fork")
            audit_trajectory(b, rows, state)
            end = b["end"]
            group.append(targets(b, rule))
        table.append(group)
    if (
        next(rows, None) is not None
        or path.with_suffix(".bin.h").stat().st_size != end * 1028
    ):
        raise ValueError("truncated binary data")
    return {
        "key": key,
        "idx": idx,
        "index": int(ix),
        "act": act,
        "n": n,
        "size": size,
        "block": digest(block),
        "factual": digest(logs[0]),
        "outcomes": table,
    }


def write(path, items):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, allow_nan=False, sort_keys=True) + "\n")
    if path.is_file() and path.read_bytes() != tmp.read_bytes():
        raise ValueError("audit changed")
    tmp.replace(path)


def collect(timeout=0):
    plan = validate()
    training = []
    check = []
    for k, i in plan.items():
        d = audit(k, i, timeout)
        board = d.pop("outcomes")
        training.append({**d, "outcomes": board[:TRAIN_REPS]})
        check.append({**d, "outcomes": board[TRAIN_REPS:]})
        if len(training) % 4 == 0:
            print(
                "audited",
                len(training),
                sum(x["n"] for x in training) * TRIALS,
                flush=True,
            )
    for p, rows in [(CHECK, check), (FIT, training)]:
        write(p, {"program": digest(PROGRAM), "data": rows})
    print("verified", len(plan), digest(FIT), flush=True)


def load(check=False):
    path = CHECK if check else FIT
    data = json.loads(path.read_text())
    plan = validate()
    meta = data["data"]
    if data["program"] != digest(PROGRAM) or [
        (r["key"], r["idx"]) for r in meta
    ] != list(plan.items()):
        raise ValueError("invalid panel")
    count = TRIALS - TRAIN_REPS if check else TRAIN_REPS
    for m in meta:
        v = np.asarray(m["outcomes"], float)
        if (
            v.shape != (count, m["n"], 4)
            or not np.isfinite(v).all()
            or not np.isin(v[:, :, [0, 3]], [0, 1]).all()
            or np.any(v < 0)
            or np.any(v > v[:, :, :1])
        ):
            raise ValueError("malformed terminal results")
    return meta


def menu(m):
    role, s = m["key"].split("-")
    raw, path = paths("binary", role, int(s))
    if digest(path) != m["block"] or digest(raw[0]) != m["factual"]:
        raise ValueError("wrong natural trajectory")
    size = m["size"]
    from itertools import islice

    it = unpack(path, np.zeros((size, 2)), np.ones(size))
    row = next(islice(it, m["index"], None))
    row["x"] = row["x"].copy()
    row["route"] = 0
    if len(row["z"]) != m["n"]:
        raise ValueError("wrong candidate count")
    return row


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--timeout", type=int, default=0)
    collect(cli.parse_args().timeout)
