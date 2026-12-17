"""Greedy A10 evaluation. Reuse a development panel for paired reference policies."""

import argparse
import json

from horizon_collect import BINARY, ROOT, TRAIN
from horizon_fit import ARMS, validated
from pivot_trial import DEV, validate_split
from pivot_trial import ROOT as REFERENCE
from pivot_trial import actors as previous
from soft_fit import actor_files, check
from v9_collect import TEST, collect, digest

BASES = ("instinct", "duet", "pivot")


def validate(label):
    validate_split()
    if set(DEV).intersection(set(TRAIN).union(TEST)):
        raise ValueError("dev overlaps training or final split")
    if label in BASES:
        path = REFERENCE / ("eval-" + label)
        files = previous(label)
        check(path, files, DEV, "eval")
    else:
        validated(label)
        path = ROOT / ("eval-" + label)
        files = actor_files(ROOT / label)
        expected = ["eval", *map(digest, [BINARY, *files]), list(DEV)]
        if json.loads((path / "config.json").read_text()) != expected:
            raise ValueError("changed evaluation")
    return path, files


def evaluate(label, jobs):
    validated(label)
    b, c, d = actor_files(ROOT / label)
    dest = ROOT / ("eval-" + label)
    collect(dest, [b, c], DEV, "eval", jobs, actor=BINARY, draft=d)
    validate(label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", nargs="+", choices=ARMS)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    for tag in args.labels:
        evaluate(tag, args.jobs)
