"""Count selectable discard opportunities in an archived simulation, without fitting."""

import json
import subprocess
from pathlib import Path

from v2_env import load
from v3_data import D


def menus(record):
    run = subprocess.run(
        ["target/release/examples/review_replay"],
        input=json.dumps(dict(record, inspect_discards=True)),
        text=True,
        capture_output=True,
        check=True,
    )
    for item in map(json.loads, run.stdout.splitlines()):
        if "discard_row" in item:
            yield item


def discard_report(trace, decisions):
    """Restrict to explicit selection menus after the first play in each fight."""
    first = {}
    for i, t in enumerate(trace):
        if t[6] == "play" and t[4] == "MASTER_PLANNER":
            first.setdefault(t[0], i)
    results = []
    for fight, idx in first.items():
        events = []
        for menu in decisions:
            j = menu["discard_row"]
            if trace[j][0] != fight or j <= idx:
                continue
            hand = menu["hand"]
            granted = {i for ids in menu["choices"] for i in ids if hand[i]["granted"]}
            picked = menu["choices"][menu["selected"]]
            events.append(
                {
                    "turn": trace[j][2],
                    "eligible_granted": [hand[i]["name"] for i in sorted(granted)],
                    "discarded": [hand[i]["name"] for i in picked],
                    "selected_granted": bool(granted.intersection(picked)),
                }
            )
        results.append(
            {"floor": trace[idx][10], "play_turn": trace[idx][2], "menus": events}
        )
    return results


if __name__ == "__main__":
    d = load(D / "confirm/upside/Silent-25935205.gz")
    result = discard_report(d["trace"], list(menus(d)))
    Path("results/discard-case.json").write_text(json.dumps(result, indent=2) + "\n")
