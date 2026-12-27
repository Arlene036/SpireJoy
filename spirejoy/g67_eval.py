"""Seed-paired A10 comparison with replay checks for censored trajectories."""

import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

from g26_eval import HEROES, STREAM, encode
from g34_eval import measurements
from g35_eval import timing
from g36_events import audit
from g44_proof import audit as proof
from g48_play import counts
from g53_screen import execute
from g67_play import ARMS, BASE, TEST, settings, stamp
from joyrm.finish39 import adjust
from joyrm.scratch27 import evaluate as brief
from joyrm.settled30 import evaluate


def replay(job, configure=settings, actors=ARMS):
    key, h, s = job
    proc = execute(*configure(key, h, s))
    g = json.loads(proc.stdout)
    logs = list(map(json.loads, proc.stderr.splitlines()))
    steps = [x for x in logs if isinstance(x, list) and len(x) == 4]
    choices = [x for x in logs if isinstance(x, list) and len(x) != 4]
    if (
        [x[0] for x in steps] != list(range(g["end"]))
        or g["trace54"]
        or g["retry"]
        or g["practice"]
        or (g["probes51"] and not actors[key.split("-")[0]].planner)
        or ("cap" in g and (g["cap"][0] != "turns" or g["won"]))
    ):
        raise ValueError(("invalid trajectory", key, h, s, g.get("cap")))
    r = dict(
        brief(g),
        hero=h,
        opening=s,
        floor=g["floor"],
        cap=int("cap" in g),
        steps=g["end"],
        stream=STREAM,
    )
    v = measurements(h, r, g)
    v.update(timing(g))
    v.update(audit(g))
    v["trace54"] = sha256(encode(steps).encode()).hexdigest()
    v["bosses3"] = sum(
        x["act"] == 3 and x["room"] == "boss" for x in g["bosses"].values()
    )
    v["resource48"] = counts([x for x in logs if isinstance(x, dict)])
    for k in ("elite", "boss"):
        v["met_" + k] = int(
            any(b["act"] == 1 and b["room"] == k for b in g["bosses"].values())
        )
    v["guarded"] = adjust(g, evaluate(g, full=True))["joy"]
    v["flags"], v["cards43"], v["choices44"] = proof(g, h, v, choices)
    v["trials56"] = sum(len(b[5][0]) for b in g["probes51"])
    v["steps56"] = len(g["probes51"])
    if any(p[7] is not None for p in g["probes51"]):
        raise ValueError("deterministic override in stochastic test")
    v["context57"] = g["kg"]
    battles = [g["bosses"][i] for i in sorted(g["bosses"], key=int)]
    second = [b for b in battles if b["act"] == 2]
    v["exit59"] = {
        "entered": int(any(t[1] == 2 for t in g["gates54"])),
        "fights": len(second),
        "cleared": sum(int(b["cleared"]) for b in second),
        "boss": int(any(b["room"] == "boss" for b in second)),
        "stop": second[-1]["room"] if second and not second[-1]["cleared"] else None,
    }
    return v


def jobs(key):
    return [(key, h, s) for s in TEST for h in HEROES]


def file(key):
    return BASE / (key + ".jsonl")


def records(key, p, partial=False):
    with p.open() as f:
        if json.loads(next(f)) != stamp(key):
            raise ValueError("changed settings")
        data = list(map(json.loads, f))
    todo = jobs(key)
    if partial:
        todo = todo[: len(data)]
    if [(key, r["hero"], r["opening"]) for r in data] != todo:
        raise ValueError("different openings")
    return data


def read(key):
    a = records(key, file(key))
    return {h: [r for r in a if r["hero"] == h] for h in HEROES}


def play(key, n):
    if file(key).exists():
        read(key)
        return
    tmp = file(key).with_suffix(".partial")
    prev = records(key, tmp, True) if tmp.exists() else []
    with ProcessPoolExecutor(n) as pool, tmp.open("a") as f:
        if not prev and not f.tell():
            print(encode(stamp(key)), file=f)
        for i, v in enumerate(pool.map(replay, jobs(key)[len(prev) :]), len(prev) + 1):
            if v["cap"] and replay((key, v["hero"], v["opening"])) != v:
                raise ValueError("unverified cap")
            print(encode(v), file=f, flush=True)
            if i % 500 == 0:
                print(key, i, flush=True)
    data = records(key, tmp)
    tmp.replace(file(key))
    print(
        key,
        [
            (
                sum(x["act1"] for x in a),
                sum(x["act2"] for x in a),
                sum(x["won"] for x in a),
            )
            for a in (data[::2], data[1::2])
        ],
        flush=True,
    )
