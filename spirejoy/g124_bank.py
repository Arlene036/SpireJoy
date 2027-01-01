"""Complete reward-menu interventions before difficult Act 2 encounters."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import g123_bank as paired
from g53_screen import execute
from g55_bank import offset
from g112_bank import start_key
from g123_play import settings, stamp
from g124_entries import BASE, file, load
from joyrm.tail124 import evaluate
from v8_collect import digest

FIELDS = (*paired.FIELDS, "L", "late")
REPS = paired.REPS
base_outcome = paired.outcome


def source(part):
    return {
        "policy": stamp("joint"),
        "prefix": digest(file(part)),
        "fields": list(FIELDS),
        "code": {
            p: digest(Path(p))
            for p in (
                "g124_bank.py",
                "g123_bank.py",
                "g118_bank.py",
                "joyrm/tail124.py",
                "joyrm/settled30.py",
                "GRAPH124_PLAN.md",
            )
        },
    }


def outcome(x, idx, j, signature, active=False):
    result = base_outcome(x, idx, j, signature, active)
    y = evaluate(x, result[0])
    return result + [y["L"], y["late"]]


def decision(g, t):
    for a, _, opts, _, j in reversed(g["picks"]):
        if a == 2 and j < len(t["cut"]) and len(opts) > 1:
            idx = offset(g, j, False)
            if idx <= t["first"] and g["bosses"][str(idx)]["act"] == 2:
                return j, idx
    return None


def collect(job):
    part, t = job
    dst = paired.path(part, t, 10)
    if dst.exists():
        return [digest(dst)]
    cmd, env = settings("joint", t["hero"], t["opening"], False)
    env["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["trace54"][: len(t["cut"])] != t["cut"]
        or g["restart62"]
        or g["retry"]
        or g["practice"]
        or start_key(g["bosses"][str(t["first"])]) != t["key"]
    ):
        raise ValueError("unmatched decision")
    choice = decision(g, t)
    if choice is None:
        return ["none"]
    return [paired.sweep(cmd, env, g, 10, *choice, dst)]


def binding():
    return patch.multiple(
        paired,
        BASE=BASE,
        FIELDS=FIELDS,
        load=load,
        source=source,
        collect=collect,
        outcome=outcome,
    )


def rows(part):
    with binding():
        yield from paired.rows(part)


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for part in sys.argv[2:]:
            paired.main(part, int(sys.argv[1]))
