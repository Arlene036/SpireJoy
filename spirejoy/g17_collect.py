"""Resample the aligned parent. Store only freely chosen suffix actions for PPO."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g8_data import mix
from g15_collect import HEAD, read
from g15_model import signal
from g16_aligned import (
    BUILD,
    FOLDER,
    ROLES,
    SRC,
    START,
    TRAIN,
    WEIGHT,
    digest,
    plan,
    replace,
    weights,
    write,
)

OUT = Path("runs/g17")
DATA = OUT / "branches"
SOURCE = BUILD / "examples/learn17.rs"
BIN = BUILD / "target/release/examples/learn17"
REPS = (1, 2)


def build():
    # advance(env, path.first) applies the intervention before the first put().
    # Keep the resume stream only for a factual identity check. Repetitions
    # 1 and 2 each use a fresh policy stream shared across all root options.
    src = replace(
        SRC.read_text(),
        [
            (
                "// These runs never write any learner rows.",
                "// Sample autonomous suffix decisions in a separate file.",
            ),
            ("_ => 0..4,", "_ => 0..3,"),
            (
                "for (_, r) in roots {",
                """
        writer.rows = Some(io::BufWriter::new(File::create(format!("{}.tail",args[6]))?));
        for (_, r) in roots {""",
            ),
            (
                "for a in 0..r.n {",
                """for a in 0..r.n {
            if rep == 0 {
                let p = natural["picks"].as_array().unwrap().iter().find(|p|p[4]==r.index).unwrap();
                if p[3]!=a {continue;}
            }""",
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
            "learn17",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def choose(g, role, seed):
    pool = {}
    for p, (idx, _, _, _, x, z) in zip(g["picks"], g["kg"], strict=True):
        if idx != p[-1]:
            raise ValueError("shifted menu")
        if len(z) >= 2:
            pool[idx] = float(np.max(signal(np.asarray(x)) * (1 - np.exp(mix(z, 0)))))
    if not pool:
        return []
    first = max(pool, key=pool.get)
    del pool[first]
    rng = np.random.default_rng([seed, ROLES.index(role), 17])
    return sorted([first] + ([int(rng.choice(list(pool)))] if pool else []))


def verify(g, lines, roots):
    it = iter(lines)
    pos = g["end"]
    for i in roots:
        j = next(j for j, p in enumerate(g["picks"]) if p[-1] == i)
        act, _, opts, chosen, _ = g["picks"][j]
        for rep in (0, *REPS):
            for a in [chosen] if not rep else range(len(opts)):
                b = next(it, None)
                if (
                    b is None
                    or b["fork"] != [i, act, rep, a, len(opts)]
                    or b["start"] != pos
                    or sum(b["counts"]) != b["end"] - pos
                ):
                    raise ValueError("incomplete menu or shifted cursor")
                pos = b["end"]
                if b.get("cap") and b["won"]:
                    raise ValueError("capped win")
                if rep == 0:
                    for key in ["deck", "won", "floor", "bosses"]:
                        if b[key] != g[key]:
                            raise ValueError(("factual replay", key))
                    if [p[:-1] for p in b["picks"]] != [
                        p[:-1] for p in g["picks"][j + 1 :]
                    ] or [r[1:] for r in b["kg"]] != [r[1:] for r in g["kg"][j + 1 :]]:
                        raise ValueError("factual draft drift")
    if next(it, None) is not None:
        raise ValueError("unexpected continuation")


def protocol():
    if plan() != json.loads((FOLDER / "plan.json").read_text()):
        raise ValueError("changed natural sampler")
    return {
        "aligned": digest(FOLDER / "records.json"),
        "source": digest(SOURCE),
        "executable": digest(BIN),
        "script": digest(Path(__file__)),
        "seeds": TRAIN,
        "weight": WEIGHT,
        "streams": list(REPS),
    }


def collect(job):
    role, seed = job
    f = DATA / f"{role}-{seed}.gz"
    parent = FOLDER / f.name
    (g,) = read(parent)
    roots = choose(g, role, seed)
    tmp = f.with_suffix(".pending")
    target = f.with_suffix(".bin")
    if not f.exists():
        a, c, d = weights(START)
        raw = subprocess.check_output(
            [BIN, a, c, role, str(seed), "trace-cal", tmp, "--draft", d],
            env=dict(
                os.environ,
                SPIRE_ROOTS=json.dumps(roots),
                SPIRE_RELATION=str(HEAD),
                VECLIB_MAXIMUM_THREADS="1",
            ),
        )
        main, *lines = map(json.loads, raw.splitlines())
        if g != main or digest(tmp) != digest(parent.with_suffix(".bin")):
            raise ValueError("changed aligned parent")
        verify(g, lines, roots)
        Path(str(tmp) + ".tail").replace(target)
        tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
        tmp.replace(f)
    main, *lines = read(f)
    if main != g:
        raise ValueError("different parent")
    verify(g, lines, roots)
    print(role, seed, len(lines) - len(roots), flush=True)
    return [digest(f), digest(target)]


def run(n):
    DATA.mkdir(parents=True, exist_ok=True)
    lock = OUT / "plan.json"
    if lock.exists() and json.loads(lock.read_text()) != protocol():
        raise ValueError("collector drift")
    write(lock, protocol())
    jobs = [(h, s) for s in TRAIN for h in ROLES]
    with ThreadPoolExecutor(n) as pool:
        answers = list(pool.map(collect, jobs))
    write(
        OUT / "inputs.json",
        dict(zip([f"{h}-{s}" for h, s in jobs], answers, strict=True)),
    )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(int(sys.argv[1]))
