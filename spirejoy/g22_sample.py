"""Replay the same training prefixes with six new paired streams and a greedy suffix.

The first two streams are stored in the original training set. Skip them in the
stream generator. Never consume a policy draw for a forced root action. Rep 0
replays the natural suffix exactly, 3..8 sample and 9 uses deployment argmax.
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
)
from g21_collect import OUT as PREV
from g21_data import validate

OUT = Path("runs/g22")
SAMPLES = OUT / "samples"
TRACE = SOURCE.with_name("repeat22.rs")
BIN = BUILD / "target/release/examples/repeat22"
REPS = (0, 3, 4, 5, 6, 7, 8, 9)


def build():
    src = SOURCE.read_text()
    pairs = [
        (
            "    let repetitions = match mode {",
            """    assert_eq!(mode,"cal");
    for _ in 0..2 * roots.len() { next(&mut streams); }
    let repetitions = match mode {""",
        ),
        ("_ => 0..3,", "_ => 0..10,"),
        (
            "let stream = if rep == 0 {",
            """if rep == 1 || rep == 2 {continue;}
            let stream = if rep == 0 || rep == 9 {""",
        ),
        (
            "let mut end = executor.simulate(path, mode,",
            """let tail = if rep == 9 { "eval" } else { mode };
                GREEDY.set(rep == 9);
                let mut end = executor.simulate(path, tail,""",
        ),
        (
            "struct Root {",
            "thread_local! { static GREEDY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }\nstruct Root {",
        ),
        (
            "let old_max = log_mass(raw, mapped, old_max);",
            "let old_max=if super::GREEDY.get(){old_max}else{log_mass(raw,mapped,old_max)};",
        ),
        (
            "let new_max = log_mass(z, mapped, new_max);",
            "let new_max=if super::GREEDY.get(){new_max}else{log_mass(z,mapped,new_max)};",
        ),
    ]
    for old, new in pairs:
        if src.count(old) != 1:
            raise ValueError(("unexpected template", old))
        src = src.replace(old, new)
    TRACE.write_text(src)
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
            "repeat22",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def protocol():
    validate("start")
    return {
        "base": digest(PREV / "start/labels.json"),
        "engine": digest(BIN),
        "source": digest(TRACE),
        "script": digest(Path(__file__)),
        "reps": list(REPS),
        "seeds": TRAIN,
        "heroes": list(ROLES),
    }


def verify(natural, lines, base, indices):
    factual = {b["fork"][0]: b for b in base if not b["fork"][2]}
    pos = natural["end"]
    it = iter(lines)
    for i in indices:
        _, act, _, c, n = factual[i]["fork"]
        for rep in REPS:
            for opt in [c] if not rep else range(n):
                b = next(it, None)
                if (
                    not b
                    or b["fork"] != [i, act, rep, opt, n]
                    or b["start"] != pos
                    or b["end"] - pos != sum(b["counts"])
                    or b.get("cap")
                    and b["won"]
                ):
                    raise ValueError("shifted continuation")
                if not rep:
                    prev = factual[i]
                    for k in (
                        "deck",
                        "won",
                        "floor",
                        "bosses",
                        "counts",
                        "visits",
                        "removals",
                    ):
                        if b[k] != prev[k]:
                            raise ValueError(("factual drift", k))
                    for k in ("kg", "picks"):

                        def comparable(game, key=k):
                            return [
                                (
                                    [j - game["start"], *rest]
                                    if key == "kg"
                                    else [j, *rest[:-1], rest[-1] - game["start"]]
                                )
                                for j, *rest in game[key]
                            ]

                        if comparable(prev) != comparable(b):
                            raise ValueError(("factual menu drift", k))
                pos = b["end"]
    if next(it, None) is not None:
        raise ValueError("extra branch")


def sample(job):
    h, s, files = job
    name = f"{h}-{s}"
    old = PREV / "start" / (name + ".gz")
    if digest(old) != files[0]:
        raise ValueError("stale source")
    natural, *base = read(old)
    idx = choose(natural, h, s)
    path = SAMPLES / old.name
    if not path.exists():
        a, c, d = actor_files(ROOT / BASE)
        with TemporaryDirectory(dir=SAMPLES) as tmp:
            rows = Path(tmp) / "rows"
            data = subprocess.check_output(
                [BIN, a, c, h, str(s), "trace-cal", rows, "--draft", d],
                env=dict(
                    os.environ,
                    SPIRE_ROOTS=json.dumps(idx),
                    SPIRE_RELATION=str(ROOT / BASE / "relation.json"),
                    VECLIB_MAXIMUM_THREADS="1",
                ),
            )
            prefix, *lines = map(json.loads, data.splitlines())
            if prefix != natural or digest(rows) != files[1]:
                raise ValueError("prefix drift")
            verify(natural, lines, base, idx)
            packed = Path(tmp) / "b.gz"
            packed.write_bytes(gzip.compress(data, compresslevel=2, mtime=0))
            Path(str(rows) + ".tail").replace(path.with_suffix(".tail"))
            packed.replace(path)
    prefix, *lines = read(path)
    if prefix != natural:
        raise ValueError("wrong natural trace")
    verify(natural, lines, base, idx)
    print(name, len(lines), flush=True)
    return name, [digest(path), digest(path.with_suffix(".tail"))]


def collect(n, small=False):
    SAMPLES.mkdir(exist_ok=True, parents=True)
    pin(SAMPLES / "plan.json", protocol())
    source = json.loads((PREV / "start/labels.json").read_text())
    jobs = [
        (h, s, source[f"{h}-{s}"]["files"])
        for s in (TRAIN[:1] if small else TRAIN)
        for h in ROLES
    ]
    with ThreadPoolExecutor(n) as pool:
        hashes = dict(pool.map(sample, jobs))
    if not small:
        pin(SAMPLES / "inputs.json", hashes)


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    collect(int(sys.argv[1]), "--small" in sys.argv)
