"""Offline nested menu exploration. Game scores are excluded from the location rule."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g6_run import graph
from g15_model import signal
from g21_collect import BASE, ROLES, ROOT, TRAIN, actor_files, choose, digest, pin, read
from g21_collect import OUT as PREV
from g22_data import SAMPLES
from g23_data import validate
from g23_sample import BUILD, SOURCE, template

OUT = Path("runs/g24")
DATA = OUT / "nested"
TRACE = BUILD / "examples/nested24.rs"
BIN = BUILD / "target/release/examples/nested24"
PLAN = Path("GRAPH24_PLAN.md")


def build():
    raw = template(SOURCE.read_text())
    src = (
        raw[: raw.index('    assert_eq!(mode,"cal");')]
        + Path("knowledge/nested24.rs").read_text()
        + raw[raw.index("\nmod prior {") :]
    )
    for old, new in (
        ("let mut streams = rng ^ 0x41ed7ac5;", ""),
        (
            "struct Root {",
            "thread_local! {static CAPTURE: std::cell::Cell<[usize;2]> = const {std::cell::Cell::new([usize::MAX;2])};}\nstruct Root {",
        ),
        ('"build" => row.is_combat,', '"fixed"=>true,'),
        (
            "if path.first.is_none() && take {",
            "if (path.first.is_none() && take) || CAPTURE.get().contains(&writer.count) {",
        ),
        (
            "if self.rows.is_some() {",
            "if self.rows.is_some() && (!GREEDY_BUILD.get() || CAPTURE.get().contains(&self.count)) {",
        ),
    ):
        if src.count(old) != 1:
            raise ValueError(old)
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
            "nested24",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def choose_pair(rows, rng):
    if not rows:
        return []
    j = int(rng.integers(len(rows)))
    width = rows[j][1]
    # Match menu width. Stable random fallback when both priorities agree.
    q = max(
        (i for i, r in enumerate(rows) if r[1] == width),
        key=lambda i: (rows[i][2:], i == j),
    )
    return [rows[t][0] for t in (j, q)]


def positions(name, picks, kg, start, rng, registry):
    rows = []

    def connects(a, b):
        return any(b in group for group in registry["sources"].get(a, []))

    for p, y in zip(picks, kg, strict=True):
        if p[-1] != y[0]:
            raise ValueError("misaligned prefix")
        if len(p[2]) < 2:
            continue
        targets = {registry["targets"].get(str(v)) for k, v in p[2] if k == 17} - {
            None,
            name,
        }
        count = 0
        if name and name in y[1]:
            count = sum(connects(name, t) or connects(t, name) for t in targets)
        rows.append(
            (p[-1] - start, len(p[2]), count, float(signal(np.array(y[4])).max()))
        )
        if len(rows) == 4:
            break
    return choose_pair(rows, rng)


def original(hero, s):
    t = f"{hero}-{s}.gz"
    g = read(PREV / "start" / t)[0]
    root = {p[-1]: p[2] for p in g["picks"]}
    reg = graph()
    plan, ref = {}, {}
    with gzip.open(SAMPLES / t) as f:
        for line in f:
            b = json.loads(line)
            if "fork" not in b or b["fork"][2] != 9:
                continue
            i, _, _, a, _ = b["fork"]
            k, v = root[i][a]
            name = reg["targets"].get(str(v)) if k == 17 else None
            seed = [24, ROLES.index(hero), s, i, a]
            plan[f"{i}-{a}"] = positions(
                name, b["picks"], b["kg"], b["start"], np.random.default_rng(seed), reg
            )
            ref[i, a] = b
    return g, plan, ref


def equal(a, b, offset=None):
    for k in ("deck", "won", "bosses", "floor", "cap"):
        if a.get(k) != b.get(k):
            raise ValueError(("replay", k))
    start = 0 if offset is None else offset + 1
    for k in ("kg", "picks"):

        def trim(row, k=k):
            return row[1:] if k == "kg" else row[:-1]

        if list(map(trim, a[k][start:])) != list(map(trim, b[k])):
            raise ValueError(("prefix", k))


def inspect(g, plan, ref, lines):
    it = iter(lines)
    cursor = g["end"]

    def checked():
        nonlocal cursor
        val = next(it, None)
        if (
            not val
            or val["start"] != cursor
            or val["end"] - cursor != sum(val["counts"])
            or "cap" in val
        ):
            raise ValueError("incomplete or capped")
        cursor = val["end"]
        return val

    for i, a in sorted(ref):
        u = checked()
        if u["fork"] != ref[i, a]["fork"]:
            raise ValueError("root alignment")
        equal(ref[i, a], u)
        picks = {p[-1] - u["start"]: (j, p) for j, p in enumerate(u["picks"])}
        for d in sorted(set(plan[f"{i}-{a}"])):
            j, p = picks[d]
            n = len(p[2])
            for b in range(n):
                v = checked()
                if v["fork"] != [i, a, d, b, n]:
                    raise ValueError("action coverage")
                if b == p[3]:
                    equal(u, v, j)
    if next(it, None) is not None:
        raise ValueError("extra branches")


def sample(task):
    hero, s, lock = task
    tag = f"{hero}-{s}"
    file = DATA / (tag + ".gz")
    if digest(SAMPLES / file.name) != lock:
        raise ValueError("wrong archived prefix")
    g, plan, ref = original(hero, s)
    idx = choose(g, hero, s)
    if not file.exists():
        a, c, d = actor_files(ROOT / BASE)
        with TemporaryDirectory(dir=DATA) as temp:
            path = Path(temp) / "main"
            body = subprocess.check_output(
                [BIN, a, c, hero, str(s), "trace-cal", path, "--draft", d],
                env=dict(
                    os.environ,
                    SPIRE_ROOTS=json.dumps(idx),
                    SPIRE_NEST=json.dumps(plan),
                    SPIRE_RELATION=str(ROOT / BASE / "relation.json"),
                    VECLIB_MAXIMUM_THREADS="1",
                ),
            )
            parent, *lines = map(json.loads, body.splitlines())
            if parent != g or digest(path) != digest(
                (PREV / "start" / tag).with_suffix(".bin")
            ):
                raise ValueError("prefix changed")
            inspect(g, plan, ref, lines)
            tmp = Path(temp) / "output.gz"
            tmp.write_bytes(gzip.compress(body, compresslevel=2, mtime=0))
            path.with_suffix(".tail").replace(file.with_suffix(".tail"))
            pin(file.with_suffix(".json"), plan)
            tmp.replace(file)
    else:
        parent, *lines = read(file)
        if parent != g or plan != json.loads(file.with_suffix(".json").read_text()):
            raise ValueError("stale")
        inspect(g, plan, ref, lines)
    print(tag, len(ref), len(lines), flush=True)
    return tag, [digest(file.with_suffix(ext)) for ext in (".gz", ".tail", ".json")]


def protocol():
    validate()
    return {
        k: digest(v)
        for k, v in {
            "build": TRACE,
            "bin": BIN,
            "code": Path(__file__),
            "plan": PLAN,
            "archive": SAMPLES / "inputs.json",
            "parent": PREV / "start/labels.json",
            "template": Path("knowledge/nested24.rs"),
        }.items()
    }


def run(n, small):
    DATA.mkdir(parents=True, exist_ok=True)
    pin(OUT / "plan.json", protocol())
    locks = json.loads((SAMPLES / "inputs.json").read_text())
    jobs = [(h, s, locks[f"{h}-{s}"][0]) for s in TRAIN for h in ROLES]
    with ThreadPoolExecutor(n) as pool:
        results = dict(pool.map(sample, jobs[:2] if small else jobs))
    if not small:
        pin(OUT / "inputs.json", results)


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    run(int(sys.argv[1]), "--small" in sys.argv)
