"""Complete the 2 x 2 follow-up design at the original 256 menus.

Only the named tower samples. Every decision consumes one random draw, even on
the greedy tower, to retain pairing by step with streams 1 and 2 from Graph 21.
The graph's normalization is determined by the build tower's mode alone.
"""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g21_build import BUILD, SOURCE
from g21_collect import (
    BASE,
    ROLES,
    ROOT,
    TRAIN,
    actor_files,
    choose,
    digest,
    pin,
    read,
    verify,
)
from g21_collect import OUT as PREV
from g22_data import RESULT, validate

OUT = Path("runs/g23")
TRACE = BUILD / "examples/cross23.rs"
BIN = BUILD / "target/release/examples/cross23"
HYBRIDS = ("build", "combat")


def template(src):
    pairs = [
        (
            "struct Root {",
            """thread_local! { static GREEDY_BUILD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
struct Root {""",
        ),
        (
            "let old_max = log_mass(raw, mapped, old_max);",
            "let old_max = if super::GREEDY_BUILD.get() {old_max} else {log_mass(raw,mapped,old_max)};",
        ),
        (
            "let new_max = log_mass(z, mapped, new_max);",
            "let new_max = if super::GREEDY_BUILD.get() {new_max} else {log_mass(z,mapped,new_max)};",
        ),
        (
            'if mode == "cal" {\n                            for x in &mut z {',
            "if !GREEDY_BUILD.get() {\n                            for x in &mut z {",
        ),
        (
            'let c = if mode == "eval" || mode == "panel" {',
            """let greedy = match mode {
            "cal" => false,
            "build" => row.is_combat,
            "combat" => !row.is_combat,
            _ => panic!("unexpected suffix treatment"),
        };
        let c = if greedy {
            next(&mut path.rng);""",
        ),
        (
            "let repetitions = match mode {",
            """assert_eq!(mode,"cal");
        let hybrid=std::env::var("SPIRE_HYBRID").unwrap();
        assert!(matches!(hybrid.as_str(),"build"|"combat"));
        let repetitions = match mode {""",
        ),
        (
            "let mut end = executor.simulate(path, mode,",
            """let suffix=if rep==0 {mode} else {hybrid.as_str()};
        GREEDY_BUILD.set(suffix=="combat");
        let mut end = executor.simulate(path, suffix,""",
        ),
    ]
    for a, b in pairs:
        if src.count(a) != 1:
            raise ValueError(("unexpected template", a))
        src = src.replace(a, b)
    return src


def build():
    TRACE.write_text(template(SOURCE.read_text()))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", TRACE], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--example",
            "cross23",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def protocol():
    validate()
    return {
        "prefix": digest(PREV / "start/labels.json"),
        "matched": digest(RESULT),
        "source": digest(TRACE),
        "engine": digest(BIN),
        "script": digest(Path(__file__)),
        "sampled": list(HYBRIDS),
        "streams": [1, 2],
        "heroes": list(ROLES),
        "starts": TRAIN,
    }


def sample(task):
    k, h, s, lock = task
    name = f"{h}-{s}"
    path = OUT / k / (name + ".gz")
    ref = PREV / "start" / path.name
    if digest(ref) != lock[0]:
        raise ValueError("stale prefix")
    natural = read(ref)[0]
    idx = choose(natural, h, s)
    if not path.exists():
        a, c, d = actor_files(ROOT / BASE)
        with TemporaryDirectory(dir=path.parent) as td:
            rows = Path(td) / "prefix"
            raw = subprocess.check_output(
                [BIN, a, c, h, str(s), "trace-cal", rows, "--draft", d],
                env=dict(
                    os.environ,
                    SPIRE_ROOTS=json.dumps(idx),
                    SPIRE_RELATION=str(ROOT / BASE / "relation.json"),
                    SPIRE_HYBRID=k,
                    VECLIB_MAXIMUM_THREADS="1",
                ),
            )
            g, *lines = map(json.loads, raw.splitlines())
            if g != natural or digest(rows) != lock[1]:
                raise ValueError("prefix drift")
            verify(g, lines, idx)
            tmp = Path(td) / "suffix.gz"
            tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
            Path(str(rows) + ".tail").replace(path.with_suffix(".tail"))
            tmp.replace(path)
    g, *lines = read(path)
    if g != natural:
        raise ValueError("mismatched game")
    verify(g, lines, idx)
    print(k, name, len(lines), flush=True)
    return (k + "/" + name, [digest(path), digest(path.with_suffix(".tail"))])


def collect(n):
    for k in HYBRIDS:
        (OUT / k).mkdir(parents=True, exist_ok=True)
    pin(OUT / "plan.json", protocol())
    parents = json.loads((PREV / "start/labels.json").read_text())
    jobs = [
        (k, h, s, parents[f"{h}-{s}"]["files"])
        for s in TRAIN
        for h in ROLES
        for k in HYBRIDS
    ]
    with ThreadPoolExecutor(n) as pool:
        pin(OUT / "inputs.json", dict(pool.map(sample, jobs)))


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    collect(int(sys.argv[1]))
