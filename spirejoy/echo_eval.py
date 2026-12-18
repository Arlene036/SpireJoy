"""Use identical openings and actor interfaces. Only monitor after complete decisions."""

import argparse
import json

import echo_fit
import rise_eval
from canopy_trial import DEV
from echo_observe import BINARY, ROOT
from soft_fit import actor_files
from v9_collect import ROLES, collect, digest, read


def actors(label):
    if label == "binary":
        return rise_eval.actors(label)
    if label != "echo":
        raise ValueError("unsupported policy")
    echo_fit.validate()
    return actor_files(echo_fit.FOLDER)


def compare(new, old):
    if {
        **new,
        "bosses": {
            k: {field: value for field, value in b.items() if field != "observed"}
            for k, b in new["bosses"].items()
        },
    } != old:
        raise ValueError("passive observer changed trajectory")


def check(label):
    folder = ROOT / ("eval-" + label)
    if json.loads((folder / "config.json").read_text()) != [
        "eval",
        *map(digest, [BINARY, *actors(label)]),
        list(DEV),
    ] or {p.stem for p in folder.glob("*.gz")} != {
        f"{k}-{s}" for k in ROLES for s in DEV
    }:
        raise ValueError("invalid evaluation")
    if label == "binary":
        prev = rise_eval.check(label)
        for path in folder.glob("*.gz"):
            (fresh,) = read(path)
            (old,) = read(prev / path.name)
            compare(fresh, old)
    return folder


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=["binary", "echo"])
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
