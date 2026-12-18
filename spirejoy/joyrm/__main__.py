"""Score a deck or one or more terminal run records as JSON lines."""

import argparse
import gzip
import json
import sys

from joyrm import MODEL, RewardModel
from joyrm.realized import RealizedRewardModel
from joyrm.reuse import ReuseRewardModel
from joyrm.review import audit

DEFAULT_VERSION = 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", nargs="?", default="-", help="JSONL, JSONL.gz, or stdin")
    p.add_argument("--version", type=int, choices=[1, 2, 3], default=DEFAULT_VERSION)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--pretty", action="store_true")
    p.add_argument(
        "--audit", action="store_true", help="check observed use and one-card removals"
    )
    args = p.parse_args()
    rm = {1: RewardModel, 2: RealizedRewardModel, 3: ReuseRewardModel}[args.version](
        args.model
    )
    stream = (
        sys.stdin
        if args.input == "-"
        else (gzip.open if args.input.endswith(".gz") else open)(
            args.input, "rt", encoding="utf-8"
        )
    )
    with stream:
        for line in stream:
            if line.strip():
                game = json.loads(line)
                sheet = rm.evaluate(game)
                if args.audit:
                    sheet["audit"] = audit(rm, game, sheet)
                print(
                    json.dumps(
                        sheet,
                        ensure_ascii=False,
                        allow_nan=False,
                        indent=2 if args.pretty else None,
                    )
                )


if __name__ == "__main__":
    main()
