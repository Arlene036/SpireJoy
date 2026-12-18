"""Same-episode A10 comparison. Strength observations cannot affect action selection."""

import argparse
import json

from canopy_trial import DEV, verify
from rise_capture import BINARY, ROOT
from rise_fit import FOLDER, validate
from soft_fit import actor_files
from v9_collect import ROLES, collect, digest, read


def actors(label):
    if label == "binary":
        return verify(label)[1]
    if label != "rise":
        raise ValueError("unsupported actor")
    validate()
    return actor_files(FOLDER)


def check(label):
    where = ROOT / ("eval-" + label)
    if json.loads((where / "config.json").read_text()) != [
        "eval",
        *map(digest, [BINARY, *actors(label)]),
        list(DEV),
    ] or {p.stem for p in where.glob("*.gz")} != {
        f"{k}-{s}" for k in ROLES for s in DEV
    }:
        raise ValueError("invalid panel")
    if label == "binary":
        src, _ = verify(label)
        for p in sorted(where.glob("*.gz")):
            (g,) = read(p)
            (other,) = read(src / p.name)
            other.pop("suffix")
            for b in g["bosses"].values():
                b.pop("strength")
                b.pop("opening_index")
            if g != other:
                raise ValueError(f"observer changed {p}")
    return where


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=["binary", "rise"])
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    policy = actors(args.label)
    collect(
        ROOT / ("eval-" + args.label),
        policy[:2],
        DEV,
        "eval",
        args.jobs,
        actor=BINARY,
        draft=policy[2],
    )
    print("verified", check(args.label))
