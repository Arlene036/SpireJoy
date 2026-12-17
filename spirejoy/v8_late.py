"""Post-hoc extension. Select an overlooked menu position without observing its offer."""

import argparse
import gzip
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from v8_fork import REPS, ROOT, digest, path, schedule, verify, weights
from v8_fork_data import parse

SIM = Path("target/release/examples/v8_late")
DIR = ROOT / "late"


def offsets(visits, role, start):
    pool = [(i, j) for i, n in enumerate(visits) for j in range(5, n)]
    result = list(visits)
    if pool:
        i, j = random.Random(f"late-v1-{role}-{start}").choice(pool)
        result[i] = j
    return result


def plan():
    verify("sample")
    for role, s, part, _ in schedule():
        with gzip.open(path("sample", role, s)) as f:
            end = next(json.loads(line) for line in f if b'"done":true' in line)
        yield (
            role,
            s,
            part,
            end["visits"],
            end["outcome"],
            offsets(end["visits"], role, s),
        )


def check(items, create=False):
    stamp = DIR / "manifest.json"
    new = json.dumps(
        {
            "sim": digest(SIM),
            "policies": [digest(p) for p in weights("parent")],
            "repeats": REPS,
            "plan": items,
        },
        indent=2,
    )
    if create and not stamp.exists():
        stamp.write_text(new)
    if stamp.read_text() != new:
        raise ValueError("Stale late sample")


def task(entry):
    role, s, _, visits, outcome, at = entry
    loc = path("late", role, s)
    if not loc.exists():
        cmd = [
            SIM,
            *weights("parent"),
            role,
            str(s),
            str(REPS),
            "0",
            ",".join(map(str, at)),
        ]
        raw = subprocess.check_output(cmd)
        rows = list(map(json.loads, raw.splitlines()))
    else:
        with gzip.open(loc) as f:
            rows = list(map(json.loads, f))
    end = rows[-1]
    if (end["visits"], end["outcome"], end["offsets"]) != (visits, outcome, at):
        raise ValueError("Late replay diverged from the sampled parent trajectory")
    data = parse(rows, role, s, 0)
    if not loc.exists():
        tmp = loc.with_suffix(".part")
        tmp.write_bytes(gzip.compress(raw, compresslevel=1))
        tmp.replace(loc)
        print(
            "done late",
            role,
            s,
            len(data),
            sum(len(m["grid"]) for m in data),
            flush=True,
        )
    return data


def panels():
    items = list(plan())
    check(items)
    result = {"train": [], "validation": []}
    for entry in items:
        if not path("late", entry[0], entry[1]).exists():
            raise ValueError("Late panel incomplete")
        result[entry[2]].extend(task(entry))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    items = list(plan())
    check(items, create=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(task, items))
