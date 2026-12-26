"""Separate credit earned before a stall from credit earned afterwards."""

import json
from collections import Counter
from pathlib import Path

from g14_cycle import cycle
from g36_design import ARMS, OUT
from g36_eval import POLICIES, STREAM, collect, read
from g36_recover import check
from g36_report import save
from joyrm.settled30 import credit, scalar, trace, window
from v8_collect import digest
from v9_score import raw


def score(b):
    limit = window(b, True)
    events = b["events"]
    ledger = raw(b, limit, True)["ledger"]
    ticks = trace(b, limit=limit)[0]
    last = max(
        (
            events[i][1][0]
            for i, _, v in [*ledger, *ticks]
            if events[i][1][3][0] == "hit" and v > 0
        ),
        default=0,
    )
    return {
        "last_hit": last,
        "turns": b["turns"],
        "eight": scalar(credit(b)[0]),
        "through_last_hit": scalar(credit(b, limit=max(1, last))[0]),
        "full": scalar(credit(b, limit=limit)[0]),
    }


def aggregate(key):
    result = {}
    for h, rows in read(key).items():
        count = Counter()
        for r in rows:
            if not r["lost_long"]:
                continue
            _, game = collect(POLICIES[key], h, r["opening"], STREAM)
            fights = [
                b
                for b in game["bosses"].values()
                if not b["cleared"] and window(b, True) > 8
            ]
            if len(fights) != r["lost_long"]:
                raise ValueError("different battle")
            for b in fights:
                z = score(b)
                tail = z["turns"] - z["last_hit"]
                gain = z["full"] - z["through_last_hit"]
                count.update(
                    long_losses=1,
                    flat_tail=int(tail >= 3 and z["last_hit"] > 0),
                    late_gain=int(z["full"] > z["eight"] + 1e-9),
                    post_gain=int(tail >= 3 and z["last_hit"] > 0 and gain > 1e-9),
                    long_tail=int(tail >= 20 and z["last_hit"] > 0),
                )
        result[h] = count
    return result


def study():
    result = {
        "actors": {k: aggregate(k) for k in ARMS},
        "source": digest(Path(__file__)),
    }
    saved = list((OUT / "repeat-interrupted").glob("check*.json"))
    if saved:
        (path,) = saved
        game, *forks = json.loads(path.read_text())
        entry = check(game, forks)
        (trial,) = [x for x in forks if "cap" in x]
        b = list(trial["bosses"].values())[-1]
        result["case"] = {
            **entry,
            **score(b),
            "compression": cycle(b),
            "cap": trial["cap"][0],
            "floor": trial["floor"],
            "archive": digest(path),
        }
    save("-stall", result)


if __name__ == "__main__":
    study()
