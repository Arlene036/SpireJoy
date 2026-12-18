"""Held A10 starts for the full graph ablation. Never tune on this panel."""

import argparse
import json
from pathlib import Path

from g5_holdout import SEEDS as OLD
from g6_run import OUT, manifest, run, spec
from kg_run import EVAL, ROLES, ROOT, TRAIN, check, digest, read, write

PANEL = list(range(98671000, 98671016)) + list(range(98739000, 98739016))
ARMS = {
    "w": "edgewin",
    "plain": "edgeplain",
    "light": "rel6light",
    "strong": "rel6strong",
    "rotate": "rel6false",
    "internal": "rel6strong",
    "inference": "edgeplain",
}
FOLDER = OUT / "fresh"
LOCK = {
    "arms": ARMS,
    "starts": PANEL,
    "primary": ["strong", "plain", "w"],
    "doses": [1, 2],
    "outcomes": ["wins", "high", "with_transfer"],
}


def policy(key):
    if key in ("w", "plain", "internal"):
        return {**spec("light"), "scale": 0}
    if key == "inference":
        return spec("strong")
    path = ROOT / ARMS[key]
    info = json.loads((path / "summary.json").read_text())
    if digest(path / "relation.json") != info["relation"] or any(
        digest(Path(f)) != v for f, v in info["source"].items()
    ):
        raise ValueError("stale weights")
    return json.loads((path / "relation.json").read_text())


def validate(key):
    p = FOLDER / key
    expect = manifest(ARMS[key], policy(key), PANEL, False)
    if json.loads((p / "config.json").read_text()) != expect or json.loads(
        (p / "relation.json").read_text()
    ) != policy(key):
        raise ValueError("panel config")
    return p


def zero():
    # Verify the private engine with no relation weight, including complete combat events.
    path = OUT / "check"
    run([(path, ARMS["plain"], policy("plain"))], EVAL[:2], False, 4)
    for s in EVAL[:2]:
        for h in ROLES:
            name = f"{h}-{s}.gz"
            (a,) = read(path / name)
            (b,) = read(check(ARMS["plain"], 0, False) / name)
            for row in b["kg"]:
                row[2] = [0.0] * len(row[2])
            if a != b:
                raise ValueError(
                    ("control replay failed", h, s, [k for k in a if a[k] != b.get(k)])
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("keys", nargs="*")
    cli.add_argument("--jobs", type=int, default=11)
    cli.add_argument("--preflight", action="store_true")
    args = cli.parse_args()
    if set(PANEL).intersection([*TRAIN, *EVAL, *OLD]) or len(set(PANEL)) != 32:
        raise ValueError("overlap")
    write(OUT / "lock.json", LOCK)
    if args.preflight:
        zero()
    keys = args.keys or ARMS
    run([(FOLDER / k, ARMS[k], policy(k)) for k in keys], PANEL, False, args.jobs)
    for k in keys:
        validate(k)
