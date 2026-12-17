"""Fixed, disjoint A10 pilot panels. No deck, rating or card-name selection."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

ROOT = Path("runs/v8b")
BASE = Path("net.e2ew")
ACTOR = Path("target/release/examples/v8_rollout")
ROLES = ("Ironclad", "Silent")
PANELS = {
    "warm": range(88110000, 88110004),
    "train": range(88120000, 88120008),
    "warm2": range(88110004, 88110012),
    "train2": range(88120008, 88120016),
    "eval": range(88130000, 88130016),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def directory(label):
    return ROOT / label


def panel(label):
    return PANELS.get(label, PANELS["eval"])


def files(label):
    return [
        (role, s, directory(label) / f"{role}-{s}.gz")
        for s in panel(label)
        for role in ROLES
    ]


def policies(label):
    if label == "joint":
        return ROOT / "build.e2ew", ROOT / "combat.e2ew"
    return BASE, BASE


def manifest(label):
    b, c = policies(label)
    return {
        "build": digest(b),
        "combat": digest(c),
        "actor": digest(ACTOR),
        "mode": "sample" if label in ("warm", "warm2", "train", "train2") else "greedy",
        "seeds": list(panel(label)),
    }


def verify(label):
    if json.loads((directory(label) / "manifest.json").read_text()) != manifest(label):
        raise ValueError(f"Inconsistent {label} rollout provenance")


def read(label):
    verify(label)
    for role, s, path in files(label):
        with gzip.open(path) as f:
            *rows, last = map(json.loads, f)
        if (last["char"], int(last["seed"])) != (role, s) or last["outcome"] not in (
            "won",
            "lost",
        ):
            raise ValueError(path)
        yield rows, last


def collect(label, jobs):
    directory(label).mkdir(parents=True, exist_ok=True)
    path = directory(label) / "manifest.json"
    meta = manifest(label)
    if not path.exists():
        path.write_text(json.dumps(meta, indent=2))
    verify(label)

    def one(inputs):
        role, s, dest = inputs
        if dest.exists():
            return
        cmd = [ACTOR, *policies(label), role, str(s), meta["mode"]]
        partial = dest.with_suffix(".part")
        with (
            subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc,
            gzip.open(partial, "wb", compresslevel=1) as f,
        ):
            last = None
            for last in proc.stdout:
                f.write(last)
            if proc.wait() or not last:
                raise RuntimeError(cmd)
            end = json.loads(last)
            if end.get("outcome") not in ("won", "lost"):
                raise RuntimeError((cmd, end.get("error")))
        partial.replace(dest)
        print(label, role, s, end["outcome"], end["floor"], flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, files(label)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "labels",
        nargs="+",
        choices=["warm", "warm2", "train", "train2", "baseline", "joint"],
    )
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    for label in args.labels:
        collect(label, args.jobs)
