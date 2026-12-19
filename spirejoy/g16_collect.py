"""Paired post-fork interventions. The initial run must reproduce bit for bit."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g7_build import replace
from g15_collect import (
    BUILD,
    DATA,
    ROLES,
    START,
    TRAIN,
    digest,
    plan,
    read,
    select,
    weights,
    write,
)
from g15_collect import OUT as OLD
from g15_collect import SOURCE as ORIGINAL

OUT = Path("runs/g16")
RULE = Path("knowledge/roll16.rs")
SOURCE = BUILD / "examples/roll16.rs"
BIN = BUILD / "target/release/examples/roll16"
STREAMS = (2, 3)
# rho, support logits multiplier, combat temperature. Flat is a matched
# exploration control using a uniform target under the same activation mask.
ARMS = {
    "graph": (0.35, 6.0, 1.0),
    "combat": (0.0, 0.0, 1.15),
    "both": (0.35, 6.0, 1.15),
    "flat": (0.35, 0.0, 1.0),
    "same": (0.0, 0.0, 1.0),
}


def build():
    src = replace(
        ORIGINAL.read_text(),
        [
            (
                "kg.order = path.order;",
                """kg.order = path.order;
        let mut temperature=1.;
        if path.first.is_some() {
            let config: [f64;3]=serde_json::from_str(&std::env::var("SPIRE_SUFFIX").unwrap()).unwrap();
            kg.exploration=(config[0], config[1]);
            temperature=config[2] as f32;
        }""",
            ),
            (
                'let c = if mode == "eval"',
                '''if row.is_combat && d.dtype != dt::CARD_REWARD && temperature != 1. {
         for x in &mut z {*x/=temperature;}
      }
      let c = if mode == "eval"''',
            ),
            ("for a in 0..r.n {", "if rep<2 {continue;} for a in 0..r.n {"),
            (
                "    pub struct Prior {",
                RULE.read_text() + "\n pub struct Prior {pub exploration:(f64,f64),",
            ),
            (
                "graph: serde_json::from_str(include_str!",
                "exploration:(0.,0.), graph: serde_json::from_str(include_str!",
            ),
            (
                "let delta: Vec<_> = z.iter()",
                "explore_support(z,&x,&valid,self.exploration.0,self.exploration.1); let delta: Vec<_> = z.iter()",
            ),
        ],
    )
    SOURCE.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", SOURCE], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll16",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def protocol():
    if json.loads((OLD / "sampling.json").read_text()) != plan():
        raise ValueError("parent sampler changed")
    return {
        "arms": {k: list(v) for k, v in ARMS.items()},
        "streams": list(STREAMS),
        "openings": TRAIN,
        "parent": digest(OLD / "inputs.json"),
        "sampler": digest(BIN),
        "source": digest(SOURCE),
        "rule": digest(RULE),
        "script": digest(Path(__file__)),
    }


def split(g, lines, indices):
    roots = {}
    for idx in sorted(indices):
        p = next(p for p in g["picks"] if p[-1] == idx)
        n = len(p[2])
        roots[idx] = [[idx, p[0], r, a, n] for r in STREAMS for a in range(n)]
    if [b["fork"] for b in lines] != [
        v for rows in roots.values() for v in rows
    ] or any(b.get("cap") for b in lines):
        raise ValueError("incomplete continuation")
    return {i: [b for b in lines if b["fork"][0] == i] for i in roots}


def collect(job):
    arm, h, s = job
    f = OUT / arm / f"{h}-{s}.gz"
    b = DATA / f.name
    g, *lines = read(b)
    chosen = select(g, h, s)
    if not f.exists():
        a, c, d = weights(START)
        tmp = f.with_suffix(".pending")
        raw = subprocess.check_output(
            [BIN, a, c, h, str(s), "trace-cal", tmp, "--draft", d],
            env=dict(
                os.environ,
                SPIRE_RELATION=str(OLD / "initial.json"),
                SPIRE_ROOTS=json.dumps(chosen),
                SPIRE_SUFFIX=json.dumps(ARMS[arm]),
                VECLIB_MAXIMUM_THREADS="1",
            ),
        )
        natural, tail = raw.split(b"\n", 1)
        if json.loads(natural) != g or digest(tmp) != digest(b.with_suffix(".bin")):
            raise ValueError("changed PPO data")
        split(g, list(map(json.loads, tail.splitlines())), chosen)
        tmp.write_bytes(gzip.compress(tail, compresslevel=2, mtime=0))
        tmp.replace(f)
    trials = read(f)
    split(g, trials, chosen)
    if arm == "same":
        # Forced branches write no learner rows but the writer increments the
        # absolute cursor. Only compare gameplay and relative decisions.
        def relative(x):
            return {
                **x,
                "start": 0,
                "end": x["end"] - x["start"],
                "kg": [[i - x["start"], *v] for i, *v in x["kg"]],
                "picks": [[*v, i - x["start"]] for *v, i in x["picks"]],
            }

        if list(map(relative, trials)) != [
            relative(x) for x in lines if x["fork"][2] in STREAMS
        ]:
            raise ValueError("paired stream mismatch")
    print(arm, h, s, len(trials), flush=True)
    return digest(f)


def main(jobs, arms):
    OUT.mkdir(exist_ok=True)
    write(OUT / "sampling.json", protocol())
    tasks = []
    for k in arms:
        (OUT / k).mkdir(exist_ok=True)
        tasks.extend(
            (k, h, s) for s in (TRAIN[:2] if k == "same" else TRAIN) for h in ROLES
        )
    with ThreadPoolExecutor(jobs) as pool:
        results = dict(zip(tasks, pool.map(collect, tasks), strict=True))
    for k in arms:
        write(
            OUT / k / "inputs.json",
            {f"{h}-{s}": value for (a, h, s), value in results.items() if k == a},
        )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        main(int(sys.argv[1]), sys.argv[2:] or list(ARMS))
