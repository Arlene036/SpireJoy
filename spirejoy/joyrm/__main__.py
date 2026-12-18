"""Score a deck or one or more terminal run records as JSON lines."""

import argparse
import gzip
import json
import sys

from joyrm import MODEL, RewardModel
from joyrm.evidence import audit
from joyrm.realized import RealizedRewardModel

DEFAULT_VERSION = 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", nargs="?", default="-", help="JSONL, JSONL.gz, or stdin")
    p.add_argument("--version", type=int, choices=[1, 2], default=DEFAULT_VERSION)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--pretty", action="store_true")
    p.add_argument(
        "--audit", action="store_true", help="check observed use and one-card removals"
    )
    args = p.parse_args()
    rm = (RealizedRewardModel if args.version == 2 else RewardModel)(args.model)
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
