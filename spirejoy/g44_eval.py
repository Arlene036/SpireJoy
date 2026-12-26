"""No search, action interventions or restarts on the primary evaluation set."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g34_eval import measurements
from g35_eval import timing
from g36_events import audit
from g44_data import OUT, PRE, TEST
from g44_play import BIN, POLICIES, collect, routes
from g44_proof import audit as proof
from joyrm.finish39 import adjust
from joyrm.settled30 import evaluate
from v8_collect import digest


def lock(key):
    for p in POLICIES[key]:
        if not p:
            continue
        if p in (PRE, POLICIES["random44"][0]):
            k = "practice43" if p == PRE else "random43"
            ref = json.loads(Path("results/graph43.json").read_text())["locks"][k]
        else:
            ref = json.loads((p / "training.json").read_text())
        if identity(p) != ref["model"]:
            raise ValueError("different model")
    choice = POLICIES[key][3]
    if choice == PRE:
        same = OUT / "unchanged"
        if (
            digest(same / "combat.e2ew") != identity(PRE)["combat"]
            or json.loads((same / "numeric.json").read_text()) != [0.0] * 210
        ):
            raise ValueError("turn control changed")
    elif (
        choice
        and digest(choice / "numeric.json")
        != json.loads((choice / "training.json").read_text())["numeric"]
    ):
        raise ValueError("choice projection changed")
    files = (
        "g44_eval.py",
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
        "model": routes(POLICIES[key]),
        "runner": digest(BIN),
        "stream": STREAM,
        "code": {k: digest(Path(k)) for k in files},
    }


def replay(job):
    key, h, s = job
    r, g, choices = collect(POLICIES[key], h, s, STREAM)
    v = measurements(h, r, g)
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
    return OUT / (key + ".jsonl")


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
    header = lock(key)
    tmp = file(key).with_suffix(".partial")
    prev = []
    if tmp.exists():
        prev = records(key, tmp, header, partial=True)
        for r in prev[::250]:
            if encode(replay((key, r["hero"], r["opening"]))) != encode(r):
                raise ValueError("prefix changed")
    with ThreadPoolExecutor(n) as pool, tmp.open("a") as f:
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
