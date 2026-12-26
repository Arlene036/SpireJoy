"""New-seed PPO checkpoints and their independent, matched A10 comparison."""

import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g51_eval as study
import g51_play as selfplay
from g26_eval import STREAM, encode, identity
from g34_eval import measurements
from g35_eval import timing
from g36_events import audit
from g44_proof import audit as proof
from g51_bank import ROOT
from g51_infer import BIN
from g51_more import install
from joyrm.finish39 import adjust
from joyrm.scratch27 import evaluate as brief
from joyrm.settled30 import evaluate
from v8_collect import digest

install()
BASE = ROOT / "restart"
CHECKPOINT = {
    "pre51": ("fresh", 64),
    "two51": ("fresh", 128),
    "victory51": ("victory", 128),
}
ARMS = [*selfplay.ARMS, *CHECKPOINT]


def policy(name):
    if name not in CHECKPOINT:
        return selfplay.policy(name)
    arm, step = CHECKPOINT[name]
    path = BASE / arm / f"step{step}"
    return path, path, path, None


def model(name):
    if name not in CHECKPOINT:
        return selfplay.model(name)
    p = policy(name)[0]
    arm, step = CHECKPOINT[name]
    manifest = json.loads((p.parent / "protocol.json").read_text())
    logs = list(map(json.loads, (p.parent / "history.jsonl").read_text().splitlines()))
    if step == 128:
        expected = json.loads((p.parent / "complete.json").read_text())
    else:
        expected = logs[step]["start"]
    if (
        manifest["arm"] != arm
        or manifest["initial"] != identity(p.parent / "step0")
        or any(digest(Path(k)) != v for k, v in manifest["source"].items())
        or identity(p) != expected
    ):
        raise ValueError("PPO checkpoint changed")
    return {
        "weights": expected,
        "tensor": digest(p / "scratch.pt"),
        "parameters": {},
        "initial": manifest["initial"],
        "config": selfplay.config("strict51"),
    }


def module_paths(name):
    return {} if name in CHECKPOINT else selfplay.module_paths(name)


def lock(name):
    if name not in CHECKPOINT:
        return study.lock(name)
    return {
        **study.lock("strict51"),
        "model": model(name),
        "protocol": digest(policy(name)[0].parent / "protocol.json"),
        "eval": digest(Path(__file__)),
    }


def replay(job):
    name, h, s = job
    p = policy(name)[0]
    cmd = [
        BIN,
        p / "build.e2ew",
        p / "combat.e2ew",
        h,
        str(s),
        "cal",
        "-",
        "--draft",
        p / "build.e2ew",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")}
    env.update(
        SPIRE_TEMP47="0.45",
        SPIRE_RELATION=str(p / "edges.json"),
        SPIRE_STREAM=str(STREAM),
        SPIRE_COUNTS48="1",
        SPIRE_AUDIT44="1",
        SPIRE_ROUTES47="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    proc = subprocess.run(cmd, env=env, check=True, capture_output=True, timeout=180)
    g = json.loads(proc.stdout)
    log = list(map(json.loads, proc.stderr.splitlines()))
    steps = [x for x in log if isinstance(x, list) and len(x) == 4]
    choices = [x for x in log if isinstance(x, list) and len(x) != 4]
    if (
        [x[0] for x in steps] != list(range(g["end"]))
        or g["practice"]
        or g["retry"]
        or g["probes51"]
        or "cap" in g
    ):
        raise ValueError("invalid fresh run")
    r = dict(
        hero=h,
        opening=s,
        stream=STREAM,
        floor=g["floor"],
        cap=0,
        steps=g["end"],
        **brief(g),
    )
    v = measurements(h, r, g)
    v["resource48"] = selfplay.counts([x for x in log if isinstance(x, dict)])
    v.update(timing(g))
    v.update(audit(g))
    for kind in ("elite", "boss"):
        v["met_" + kind] = int(
            any(b["act"] == 1 and b["room"] == kind for b in g["bosses"].values())
        )
    v["guarded"] = adjust(g, evaluate(g, full=True))["joy"]
    v["flags"], v["cards43"], v["choices44"] = proof(g, h, v, choices)
    return v


def read(name):
    if name not in CHECKPOINT:
        return study.read(name)
    rows = study.records(name, study.file(name), lock(name))
    return {h: [r for r in rows if r["hero"] == h] for h in study.HEROES}


def play(name, n):
    if name not in CHECKPOINT:
        raise KeyError(name)
    out = study.file(name)
    if out.exists():
        read(name)
        return
    tmp = out.with_suffix(".partial")
    header = lock(name)
    with ProcessPoolExecutor(n) as pool, tmp.open("w") as f:
        print(encode(header), file=f)
        for i, row in enumerate(pool.map(replay, study.jobs(name)), 1):
            print(encode(row), file=f)
            if i % 500 == 0:
                print(name, i, flush=True)
    study.records(name, tmp, lock(name))
    tmp.replace(out)


if __name__ == "__main__":
    for k in sys.argv[2:]:
        play(k, int(sys.argv[1]))
