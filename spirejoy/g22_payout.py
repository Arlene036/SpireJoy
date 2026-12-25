"""Read a JoyRM 17 JSON receipt from stdin and show the three training rewards."""

import argparse
import json
import math
import sys
from bisect import bisect_left, bisect_right
from pathlib import Path


def payouts(receipt, hero, calibration):
    if receipt.get("version") != "JoyRM/17":
        raise ValueError("expected a JoyRM 17 receipt")
    r = float(receipt["reward"])
    if not math.isfinite(r) or (r != 0 and not 0.1 <= r <= 1):
        raise ValueError("invalid terminal reward")
    xs = calibration[hero]
    if not xs or xs != sorted(xs) or not all(0.1 <= v <= 1 for v in xs):
        raise ValueError("invalid reference wins")
    w = int(r != 0)
    f = (bisect_left(xs, r) + bisect_right(xs, r)) / (2 * len(xs))
    floor = calibration["floor"]
    if floor != 0.02 or calibration["power"] != 4:
        raise ValueError("unexpected calibration settings")
    return {
        "hero": hero,
        "win": w,
        "standard": r,
        "fraction_of_reference_wins": f if w else None,
        "guide": w * (floor + (1 - floor) * f**4),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("hero", choices=["Silent", "Ironclad"])
    args = cli.parse_args()
    table = Path(__file__).resolve().parent / "results/graph22-calibration.json"
    print(
        json.dumps(
            payouts(json.load(sys.stdin), args.hero, json.loads(table.read_text())),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
