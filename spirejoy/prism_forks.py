"""Training-only follow-up. Select a low-support menu online, branch until terminal.

The original run and the forced choice itself are excluded from suffix rows.
Both subsequent towers act stochastically. No branch here trained Prism.
"""

import argparse
import json
import subprocess
from collections import Counter

import numpy as np

from horizon_collect import WORK
from prism_cache import draw, files, stream
from prism_collect import COMBAT_TEMP, DRAFT_TEMP, PERIOD, ROOT, TRAIN, actors, verify
from v9_collect import ROLES, collect, digest, read
from v9_data import decode

SOURCE = WORK / "examples/prism.rs"
PIN = "687f81daad2e8f16ed50191e8e947f6a0bd80b41e57df16798d3eff398ef1243"
BINARY = WORK / "target/release/examples/prism_forks"
MAX_PROB = 0.03
REPS = 2


def build():
    if digest(SOURCE) != PIN:
        raise ValueError("build the pinned exploratory observer first")
    code = SOURCE.read_text()
    for a, b in [
        (
            'assert!(path.first.is_none() && mode == "train");',
            'assert!(mode == "sweep");',
        ),
        ('"sweep" => 0..1,', f'"sweep" => 0..{REPS},'),
        ("if natural { [usize::MAX; 2] } else { [4; 2] }", "[usize::MAX; 2]"),
    ]:
        if code.count(a) != 1:
            raise ValueError("unexpected collector")
        code = code.replace(a, b)
    src = WORK / "examples/prism_forks.rs"
    src.write_text(code)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", src], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--release",
            "--example",
            "prism_forks",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def first_sparse(act, positions):
    """Only the act, row index and behavior probabilities matter. No future scan."""
    for a, i, logits in positions:
        if a != act or len(logits) < 2:
            continue
        x = np.asarray(logits, float)
        p = np.exp(x - x.max())
        if not np.isfinite(p).all():
            raise ValueError("invalid behavior policy")
        if p.min() / p.sum() < MAX_PROB:
            return i
    return None


def plan(role, j):
    dest, (src, _, _) = files(role, TRAIN[j])
    (g,) = read(src)
    with np.load(dest, allow_pickle=False) as d:
        z, offset, idx = [d[k] for k in ("logit", "offsets", "idx")]
    index = {i: m for m, i in enumerate(idx)}

    def screens():
        for act, _, opts, _, i in g["picks"]:
            if len(opts) < 2:
                continue
            m = index[i]
            a, b = offset[m : m + 2]
            if b - a != len(opts):
                raise ValueError("incomplete menu")
            yield act, i, z[a:b]

    return first_sparse(1 + j % 3, screens())


def schedule(indices):
    if len(indices) != len(set(indices)) or any(
        i not in range(len(TRAIN)) for i in indices
    ):
        raise ValueError("training indices only")
    targets = {}
    for j in indices:
        for role in ROLES:
            i = plan(role, j)
            if i is not None:
                targets[f"{role}-{TRAIN[j]}"] = int(i)
    return targets


def audit_trajectory(g, rows, s):
    """Replay the conditional sampling stream. The branch intervention has no row."""
    u = stream(s)
    heat = stream(s ^ 0xA27D87B6CA14233)
    expected = []
    if g["end"] - g["start"] != sum(g["counts"]) or len(g["fights_at_decision"]) != sum(
        g["counts"]
    ):
        raise ValueError("incomplete decisions")
    for i in range(g["start"], g["end"]):
        r = next(rows)
        if not r["sample"] or r["index"] != i or r["a"] != draw(r["logits"], next(u)):
            raise ValueError("counterfactual sampling mismatch")
        if r["is_combat"] and next(heat) % PERIOD == 0:
            expected.append(i)
    if (
        g["heated"] != expected
        or type(g["won"]) is not bool
        or (g["won"] and len(g["bosses"]) != 2)
    ):
        raise ValueError("inconsistent trajectory")


def audit(role, s, i, folder):
    dest = folder / f"{role}-{s}"
    source, inputs, hidden = files(role, s)[1]
    (original,) = read(source)
    main, *children = read(dest.with_suffix(".gz"))
    if main != original:
        raise ValueError("changed factual path")
    for path in [inputs, hidden]:
        with (folder / path.name).open("rb") as f:
            if f.read(path.stat().st_size) != path.read_bytes():
                raise ValueError("changed parent features")
    ((act, _, opts, _, _),) = [r for r in main["picks"] if r[4] == i]
    n = len(opts)
    rng = s ^ (0x9ABA60F if role == "Silent" else 0x1EDC344)
    streams = stream(rng ^ 0x41ED7AC5)
    rows = iter(decode(dest.with_suffix(".bin")))
    audit_trajectory(main, rows, rng)
    cursor = main["end"]
    if len(children) != REPS * n:
        raise ValueError("missing intervention")
    hist = Counter(menus=1, options=n, terminals=len(children))
    for rep in range(REPS):
        seed = next(streams)
        for a in range(n):
            g = children[n * rep + a]
            if g["fork"] != [i, act, rep, a, n] or g["start"] != cursor:
                raise ValueError("invalid fork order")
            audit_trajectory(g, rows, seed)
            hist.update(won=int(g["won"]), suffix_decisions=g["end"] - cursor)
            cursor = g["end"]
    if (
        next(rows, None) is not None
        or (folder / hidden.name).stat().st_size != cursor * 1028
    ):
        raise ValueError("unexpected trailing data")
    return hist


def gather(indices, workers):
    verify()
    starts = [TRAIN[j] for j in indices]
    targets = schedule(indices)
    if not targets:
        raise ValueError("no sparse menus")
    out = ROOT / "continuations" / (str(indices[0]) + "-" + str(indices[-1]))
    b, c, d = actors()
    tasks = collect(
        out,
        [b, c],
        starts,
        "sweep",
        workers,
        actor=BINARY,
        draft=d,
        roots=targets,
        sparse=True,
    )
    summary = {role: Counter() for role in ROLES}
    for role, s, p in tasks:
        summary[role].update(audit(role, s, targets[p.stem], out))
    report = {
        "support": MAX_PROB,
        "repetitions": REPS,
        "program": digest(BINARY),
        "temperatures": [DRAFT_TEMP, COMBAT_TEMP, PERIOD],
        "stats": summary,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=len(TRAIN))
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    indices = range(args.start, args.stop)
    if args.plan:
        print(len(schedule(indices)))
    else:
        if args.build:
            build()
        gather(indices, args.jobs)
