"""Separate public planning from student-only performance."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from g26_eval import HEROES, STREAM, encode
from g34_eval import measurements
from g35_eval import timing
from g36_events import audit
from g44_proof import audit as proof
from g51_bank import ROOT as BASE
from g51_bank import TEST
from g51_play import BIN, collect, model
from joyrm.finish39 import adjust
from joyrm.settled30 import evaluate
from v8_collect import digest


def lock(key):
    files = (
        "g51_play.py",
        "g50_bank.py",
        "g51_eval.py",
        "g51_runner.py",
        "g51_bank.py",
        "g51_infer.py",
        "g51_train.py",
        "GRAPH51_PLAN.md",
        "g50_train.py",
        "g50_branch.py",
        "g50_data.py",
        "g50_extend.py",
        "g50_search.py",
        "GRAPH50_PLAN.md",
        "g49_bank.py",
        "g49_branch.py",
        "g49_train.py",
        "g49_play.py",
        "g49_eval.py",
        "g49_runner.py",
        "GRAPH49_PLAN.md",
        "g48_data.py",
        "g48_play.py",
        "g48_runner.py",
        "g48_features.py",
        "GRAPH48_PLAN.md",
        "g47_play.py",
        "g47_data.py",
        "g45_runner.py",
        "g47_runner.py",
        "g46_play.py",
        "GRAPH47_PLAN.md",
        "g44_data.py",
        "g44_play.py",
        "g44_proof.py",
        "g44_runner.py",
        "g43_eval.py",
        "g43_design.py",
        "g43_evidence.py",
        "g34_eval.py",
        "g35_eval.py",
        "g36_events.py",
        "g38_receipts.py",
        "g39_cards.py",
        "g39_play.py",
        "g42_receipts.py",
        "joyrm/realized.py",
        "joyrm/settled30.py",
        "joyrm/finish39.py",
        "v9_score.py",
    )
    return {
        "model": model(key),
        "runner": digest(BIN),
        "stream": STREAM,
        "code": {k: digest(Path(k)) for k in files},
    }


def replay(job):
    key, h, s = job
    r, g, choices, telemetry, _steps = collect(key, h, s, STREAM)
    v = measurements(h, r, g)
    n = next((i for i, k, boss, _ in _steps if k == 1 and boss), len(_steps))
    v["pre_boss47"] = sha256(encode(_steps[:n]).encode()).hexdigest()
    v["resource48"] = telemetry
    v.update(timing(g))
    v.update(audit(g))
    for kind in ("elite", "boss"):
        v["met_" + kind] = int(
            any(b["act"] == 1 and b["room"] == kind for b in g["bosses"].values())
        )
    v["guarded"] = adjust(g, evaluate(g, full=True))["joy"]
    if v["cap"] and (g["cap"][0] != "turns" or v["won"]):
        raise ValueError("unexpected cap")
    if abs(v["complete_j"] - v["extended"] - v["late_lift"]) > 1e-8:
        raise ValueError("score mismatch")
    v["flags"], v["cards43"], v["choices44"] = proof(g, h, v, choices)
    return v


def jobs(key):
    return [(key, h, s) for s in TEST for h in HEROES]


def file(key):
    return BASE / (key + ".jsonl")


def records(key, path, header, *, partial=False):
    with path.open() as f:
        if json.loads(next(f)) != header:
            raise ValueError("different actor or runner")
        rows = list(map(json.loads, f))
    targets = jobs(key)
    if partial:
        targets = targets[: len(rows)]
    if [(key, r["hero"], r["opening"]) for r in rows] != targets:
        raise ValueError("wrong or incomplete openings")
    return rows


def read(key):
    rows = records(key, file(key), lock(key))
    return {h: [r for r in rows if r["hero"] == h] for h in HEROES}


def play(key, n):
    if file(key).exists():
        read(key)
        return
    BASE.mkdir(parents=True, exist_ok=True)
    header = lock(key)
    tmp = file(key).with_suffix(".partial")
    prev = []
    if tmp.exists():
        prev = records(key, tmp, header, partial=True)
        for r in prev[::250]:
            if encode(replay((key, r["hero"], r["opening"]))) != encode(r):
                raise ValueError("prefix changed")
    with ProcessPoolExecutor(n) as pool, tmp.open("a") as f:
        if not f.tell():
            print(encode(header), file=f)
        for i, r in enumerate(pool.map(replay, jobs(key)[len(prev) :]), len(prev) + 1):
            if r["cap"] and encode(r) != encode(replay((key, r["hero"], r["opening"]))):
                raise ValueError("prefix replay failed")
            print(encode(r), file=f, flush=True)
            if i % 500 == 0:
                print(key, i, flush=True)
    records(key, tmp, lock(key))
    tmp.replace(file(key))


if __name__ == "__main__":
    for key in sys.argv[2:]:
        play(key, int(sys.argv[1]))
