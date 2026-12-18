"""Greedy matched A10 evaluation. No training mixture at test time."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g7_build import replace
from g7_run import audit
from g8_collect import (
    ARMS,
    OUT,
    PLAN,
    ROLES,
    ROOT,
    TEST,
    WORK,
    digest,
    read,
    weights,
    write,
)

GATE = Path("knowledge/gate8.rs")
BIN = WORK / "target/release/examples/gated8"


def build():
    src = (WORK / "examples/embedded.rs").read_text()
    src = replace(
        src,
        [
            ("fn encode(graph:", GATE.read_text() + "\nfn encode(graph:"),
            (
                "*z = net.forward_with_relations",
                "rescale(&x,&mut residual,&self.model);\n*z = net.forward_with_relations",
            ),
        ],
    )
    p = WORK / "examples/gated8.rs"
    p.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", p], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--example",
            "gated8",
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )


def label_for(k):
    if k in ("ramp", "ramp_off"):
        return "ramp8"
    return ARMS["gate" if k == "boost" else k]


def policy(k):
    p = ROOT / label_for(k)
    if (
        digest(p / "relation.json")
        != json.loads((p / "summary.json").read_text())["relation"]
    ):
        raise ValueError("stale head")
    r = json.loads((p / "relation.json").read_text())
    if k in ("off", "gate_off", "ramp_off"):
        r["scale"] = 0.0
    if k == "boost":
        r["scale"] *= 2
    return r


def validate(k, *, folder=OUT, panel=TEST, actor=label_for, config=policy):
    path = folder / k
    path.mkdir(exist_ok=True)
    write(path / "relation.json", config(k))
    write(
        path / "lock.json",
        {
            "actors": list(map(digest, weights(actor(k)))),
            "sim": digest(BIN),
            "head": digest(path / "relation.json"),
            "starts": panel,
            "graph": digest(WORK / "examples/solo.json"),
            "T": 1,
        },
    )
    return path


def episode(job, *, folder=OUT, actor=label_for):
    k, h, s = job
    path = folder / k
    f = path / f"{h}-{s}.gz"
    r = json.loads((path / "relation.json").read_text())
    if f.exists():
        audit(read(f)[0], r)
        return
    a, b, d = weights(actor(k))
    raw = subprocess.check_output(
        [BIN, a, b, h, str(s), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_RELATION=str(path / "relation.json")),
    )
    g = json.loads(raw)
    audit(g, r)
    if g.get("cap") and g["won"]:
        raise ValueError("cap")
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(f)
    print(k, h, s, g["won"], len(g["picks"]), flush=True)


def run(keys, jobs):
    if json.loads((OUT / "lock.json").read_text())["plan"] != PLAN:
        raise ValueError("plan")
    for k in keys:
        validate(k)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(episode, [(k, h, s) for k in keys for s in TEST for h in ROLES]))
    for k in keys:
        validate(k)


if __name__ == "__main__":
    if "--boost" in sys.argv:
        run(["boost"], 4)
    elif "--ramp" in sys.argv:
        run(["ramp", "ramp_off"], 5)
    elif "--start" in sys.argv:
        build()
        run(["start"], 4)
    else:
        run([k for k in ARMS if k != "start"], 11)
