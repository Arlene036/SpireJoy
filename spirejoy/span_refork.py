"""Replay matched public draft states using the saved policy after the fork.

Start with the same frozen prefix as span_confirm. Force each legal option
once per stream. All later actions are sampled from the released policy.
Only the 29 original training menus are revisited. No development seeds.
"""

import argparse
import json

from loom_cache import SHARDS
from prism_collect import verify
from soft_fit import actor_files
from span_confirm import BINARY, gather
from span_data import ROOT
from span_fit import validate
from v9_collect import digest


def run(jobs):
    verify()
    report = validate("span")
    paths = actor_files(ROOT / "span")
    if list(map(digest, paths)) != report["actors"]:
        raise ValueError("inconsistent continuation policies")
    for a, b in SHARDS:
        gather(a, b, jobs, after=paths)
        dest = ROOT / "refork" / f"{a}-{b - 1}"
        summary = json.loads((dest / "summary.json").read_text())
        if summary["continuation_actors"] != report["actors"] or summary[
            "program"
        ] != digest(BINARY):
            raise ValueError("changed continuation or observer")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    run(args.jobs)
