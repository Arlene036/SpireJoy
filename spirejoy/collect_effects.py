"""Collect legal one-step alternatives from fresh training seeds."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from panel import check

DATA = Path("runs/effects")
SEEDS = tuple(range(62820, 62836))
ROLES = ("Ironclad", "Silent")


def collect(job):
    role, seed = job
    output = DATA / f"{role}-{seed}.jsonl"
    raw = subprocess.check_output(
        ["target/release/examples/effect_probe", role, str(seed)]
    )
    end = json.loads(raw.splitlines()[-1])
    assert end["role"] == role and int(end["seed"]) == seed
    output.write_bytes(raw)
    print(role, seed, end["outcome"], flush=True)


if __name__ == "__main__":
    check()
    DATA.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(collect, [(c, s) for s in SEEDS for c in ROLES]))
