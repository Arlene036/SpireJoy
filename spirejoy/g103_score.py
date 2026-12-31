"""Score a local run recorded with play.py --trace. No torch or game installation."""

import argparse
import json
from pathlib import Path

from joyrm.paired103 import battles, summaries
from joyrm.settled30 import evaluate, scalar


def breakdown(g):
    legacy = evaluate(g, full=True)
    rows = battles(g)
    labels = summaries(rows)
    if abs(labels["old"] - legacy["joy"]) > 1.0e-9:
        raise ValueError("terminal mismatch")
    out = []
    for i, axes in enumerate(rows):
        b = g["bosses"][str(i)]
        recent = summaries(rows[max(i - 1, 0) : i + 1])
        out.append(
            {
                "battle": i + 1,
                "act": b["act"],
                "room": b["room"],
                "clear": b["cleared"],
                "axes": axes,
                "single": scalar(axes),
                "pair_with_previous": (recent["full"] - 0.25 * recent["old"]) / 0.75
                if i
                else None,
            }
        )
    return {
        "won": legacy["won"],
        "scores": {k: labels[k] for k in ("old", "full", "peak")},
        "extension_returns": {
            k: (legacy["won"] + labels[k]) / 2 for k in ("old", "full", "peak")
        },
        "official_proxy_win": bool(legacy["won"] and labels["old"] >= 0.7),
        "battles": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    print(json.dumps(breakdown(json.loads(p.parse_args().run.read_text())), indent=2))
