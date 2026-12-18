"""Replay every sibling with status instances at both edges of a card play."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tandem_collect
import tandem_data
from echo_observe import sequences, validate_game
from horizon_collect import WORK
from joyrm.wake import thin
from relay_trace import snapshots
from rise_replay import actions
from rise_replay import jobs as prior_jobs
from v9_collect import digest, read

ROOT = Path("runs/wake")
BINARY = WORK / "target/release/examples/wake"
PIN = "ff551b175e12637a4bfec44975710a1da24c2a8ad5ce5060d0937d50d51f1013"


def build():
    src = WORK / "examples/echo.rs"
    if digest(src) != PIN:
        raise ValueError("build the pinned echo observer first")
    text = snapshots(src.read_text())
    old = "return replay(&args[2], &args[3]);"
    if text.count(old) != 1:
        raise ValueError("unsupported replay harness")
    out = WORK / "examples/wake.rs"
    out.write_text(text.replace(old, "DETAIL.set(true);\n" + old))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", out], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--release",
            "--example",
            "wake",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def jobs():
    yield from prior_jobs()
    for m in tandem_data.load():
        yield "density", tandem_collect.OUT / (m["key"] + ".gz"), 12


def replay(job):
    split, src, n = job
    role, seed = src.stem.split("-")
    dest = ROOT / "capture" / split / src.name
    signature = [digest(src), digest(BINARY), n]
    if dest.exists():
        stamp, *rows = read(dest)
        if stamp != signature:
            raise ValueError("changed archive")
        return len(rows)
    archive = read(src)
    rows = archive[1:] if n else archive[:1]
    choices = actions(src.with_suffix(".bin"), rows[-1]["end"])
    request = "".join(
        json.dumps(a) + "\n" for a in sequences(archive, rows, choices, n)
    )
    output = subprocess.check_output(
        [BINARY, "replay", role, seed], input=request, text=True
    )
    for g, line in zip(rows, output.splitlines(), strict=True):
        recovered = thin(json.loads(line))
        points = {
            k: {j: b[j] for j in ("strength", "opening_index")}
            for k, b in recovered["bosses"].items()
        }
        validate_game(g, recovered, points)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(
        gzip.compress(
            (json.dumps(signature) + "\n" + output).encode(), compresslevel=2, mtime=0
        )
    )
    tmp.replace(dest)
    return len(rows)


def observations(training):
    actor = digest(BINARY)
    for split, src, n in jobs():
        if not training and not n:
            continue
        stamp, *rows = read(ROOT / "capture" / split / src.name)
        if stamp != [digest(src), actor, n]:
            raise ValueError("inconsistent replay")
        yield from (rows[: n or 1] if training else rows[n:])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--build-only", action="store_true")
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    if args.build or args.build_only:
        build()
    if args.build_only:
        raise SystemExit(0)
    total = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        for ix, n in enumerate(pool.map(replay, jobs())):
            total += n
            if ix % 25 == 0:
                print(ix, total, flush=True)
    print("replayed", total)
    if total != 3248:
        raise ValueError("missing observations")
