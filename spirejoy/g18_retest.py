"""Confirm every selected reversal on fresh streams. This never writes learner labels."""

import gzip
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g15_data import payment
from g17_collect import BUILD, replace
from g17_data import validate
from g18_collect import (
    ARMS,
    HEAD,
    OUT,
    SRC,
    START,
    combat,
    digest,
    read,
    weights,
    write,
)
from joyrm.joy17 import Joy17RewardModel
from prism_cache import stream
from v9_data import decode

SELECTION = OUT / "flips.json"
DIR = OUT / "confirmation"
SOURCE = BUILD / "examples/confirm18.rs"
EXE = BUILD / "target/release/examples/confirm18"
N = 8
SALT = 0x61BD7883
KEYS = ("stale", "guide")


def build():
    code = replace(
        SRC.read_text(),
        [
            ("let mut streams = rng ^ 0x41ed7ac5;", f"let mut streams = rng ^ {SALT};"),
            ("_ => 0..3,", f"_ => 0..{N + 1},"),
            ("two more policy streams", "fresh confirmation streams"),
        ],
    )
    SOURCE.write_text(code)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", SOURCE], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "confirm18",
            "--offline",
            "--locked",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def records(job):
    k, h, s, idx = job
    src = OUT / "guide" / f"{h}-{s}.gz"
    path = DIR / f"{k}-{src.name}"
    if not path.exists():
        pre, post = ARMS[k]
        a, _, d = weights(START)
        with TemporaryDirectory(dir=DIR) as td:
            dest = Path(td) / "natural.bin"
            data = subprocess.check_output(
                [
                    EXE,
                    a,
                    combat(pre),
                    h,
                    str(s),
                    "trace-cal",
                    dest,
                    "--draft",
                    d,
                    "--after",
                    a,
                    combat(post),
                    d,
                ],
                env=dict(
                    os.environ,
                    SPIRE_ROOTS=json.dumps(idx),
                    SPIRE_RELATION=str(HEAD),
                    VECLIB_MAXIMUM_THREADS="1",
                ),
            )
            if digest(dest) != digest(src.with_suffix(".bin")):
                raise ValueError("nonidentical natural decisions")
            tmp = Path(td) / "simulation.gz"
            tmp.write_bytes(gzip.compress(data, mtime=0, compresslevel=2))
            dest.with_suffix(".bin.tail").replace(path.with_suffix(".tail"))
            tmp.replace(path)
    g, *lines = read(path)
    if g != read(src)[0]:
        raise ValueError("different trajectory")
    it = iter(lines)
    checks = 0
    result = {}
    rng = stream(s ^ (0x9ABA60F if h == "Silent" else 0x1EDC344) ^ SALT)
    rm = Joy17RewardModel()
    cursor = g["end"]
    cache = iter(decode(path.with_suffix(".tail")))
    row = next(cache, None)
    for i in sorted(idx):
        (p,) = [p for p in g["picks"] if p[-1] == i]
        n = len(p[2])
        y = []
        for rep in range(N + 1):
            start = next(rng) if rep else None
            for a in range(n) if rep else [p[3]]:
                b = next(it)
                if (
                    b["fork"] != [i, p[0], rep, a, n]
                    or b["start"] != cursor
                    or b.get("cap")
                ):
                    raise ValueError("action order or cap")
                cursor = b["end"]
                rows = []
                while row is not None and row["index"] < cursor:
                    if row["index"] < b["start"] or not row["sample"]:
                        raise ValueError("misaligned sample")
                    rows.append(row)
                    row = next(cache, None)
                if rep == 0:
                    if any(b[u] != g[u] for u in ("won", "deck", "floor", "bosses")):
                        raise ValueError("factual path mismatch")
                    continue
                checks += validate(b, rows, start)
                y.append(payment(b, rm))
        result[str(i)] = np.array(y).reshape(N, n, 3).tolist()
    if row is not None or next(it, None) is not None:
        raise ValueError("extra branches")
    print(k, h, s, len(lines), checks, flush=True)
    return result, checks


def diagnose(old, new, i, j):
    if old.shape != new.shape or old.ndim != 2 or old.shape[0] < 2:
        raise ValueError("unpaired repeat")
    a, b = old[:, i] - old[:, j], new[:, j] - new[:, i]
    return {
        "old_margin": float(a.mean()),
        "new_margin": float(b.mean()),
        "both": int(((a > 1e-8) & (b > 1e-8)).sum()),
        "confirmed": bool(min(a.mean(), b.mean()) > 1e-8),
    }


def run(n):
    DIR.mkdir(exist_ok=True)
    metadata = {
        "selection": digest(SELECTION),
        "code": digest(Path(__file__)),
        "source": digest(SOURCE),
        "binary": digest(EXE),
        "plan": digest(OUT / "plan.json"),
        "streams": N,
        "salt": SALT,
    }
    write(DIR / "seal.json", metadata)
    selection = json.loads(SELECTION.read_text())
    by = defaultdict(list)
    for r in selection:
        by[r["hero"], r["seed"]].append(r["menu"])
    jobs = [(k, h, s, idx) for (h, s), idx in by.items() for k in KEYS]
    with ThreadPoolExecutor(n) as pool:
        out = list(pool.map(records, jobs))
    values = {
        (k, h, s): score for (k, h, s, _), (score, _) in zip(jobs, out, strict=True)
    }
    rows = []
    for r in selection:
        h, s, i = r["hero"], r["seed"], r["menu"]
        old, new = [np.array(values[k, h, s][str(i)]) for k in KEYS]
        if old.shape != (N, len(r["offers"]), 3) or old.shape != new.shape:
            raise ValueError("missing legal option")
        rows.append(
            {
                "hero": h,
                "seed": s,
                "menu": i,
                "pay": {
                    k: v[:, :, 2].tolist()
                    for k, v in zip(KEYS, (old, new), strict=True)
                },
                "pairs": [
                    [a, b, diagnose(old[:, :, 2], new[:, :, 2], a, b)]
                    for a, b in r["pairs"]
                ],
            }
        )
    counts = {
        "checks": sum(x for _, x in out),
        "branches": sum(len(r["offers"]) * N * 2 for r in selection),
        "pairs": sum(len(r["pairs"]) for r in rows),
        "confirmed": sum(x[2]["confirmed"] for r in rows for x in r["pairs"]),
    }
    print(counts, flush=True)
    write(
        OUT / "confirmation.json", {"plan": metadata, "totals": counts, "records": rows}
    )
    # Keep every run-level record in the offline workspace.
    by_role = {}
    for h in sorted({r["hero"] for r in rows}):
        subset = [r for r in rows if r["hero"] == h]
        pairs = [p[2] for r in subset for p in r["pairs"]]
        by_role[h] = {
            "menus": len(subset),
            "pairs": len(pairs),
            "confirmed": sum(p["confirmed"] for p in pairs),
            "same_stream": sum(p["both"] for p in pairs),
        }
    write(
        Path("results/graph18-confirmation.json"),
        {"plan": metadata, "totals": counts, "by_role": by_role},
    )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(int(sys.argv[1]))
