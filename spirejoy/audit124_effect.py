"""Check mechanism evidence separately from the short-run effect of one action."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from audit124_repeat import (
    ACTOR,
    EXTRA,
    OPENING,
    REPS,
    TRIAL,
    J,
    bank,
    execute,
    offset,
    settings,
)
from g26_eval import encode
from g81_settlement import observe
from v8_collect import digest


def evidence():
    c, e = settings(ACTOR, "Silent", OPENING, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    at = offset(g, J, True)
    observed = []
    original = bank.outcome

    def capture(x, idx, j, signature, active):
        b = x["bosses"][str(idx)]
        o = observe(b).get("MASTER_PLANNER", Counter())
        observed.append(
            {
                "played": int(o["played"] > 0),
                "marked_plays": o["marked"],
                "triggered": int(o["marked"] > 0),
                "cleared": int(b["cleared"]),
                "any_discard": int(
                    any(e[0] == "discard" for _, (_, _, _, e) in b["events"])
                ),
                "any_auto": int(
                    any(e[0] == "play" and e[3] for _, (_, _, _, e) in b["events"])
                ),
                "trigger_win": int(b["cleared"] and o["marked"] > 0),
            }
        )
        return original(x, idx, j, signature, active)

    with (
        TemporaryDirectory() as td,
        patch.multiple(bank, REPS=REPS + EXTRA, outcome=capture),
    ):
        dst = Path(td) / "repeat.npz"
        if bank.sweep(c, e, g, 1, J, at, dst) == "cap":
            raise ValueError("incomplete rollout")
        with np.load(dst) as x, np.load(TRIAL) as y:
            if any(not np.array_equal(x[k], y[k]) for k in x.files):
                raise ValueError("unmatched outcomes")
            n = int(x["n_classes"])
    if len(observed) != (REPS + EXTRA) * n:
        raise ValueError("count")
    return {
        "opening": OPENING,
        "step": J,
        "streams": [REPS, EXTRA],
        "dependencies": {
            f: digest(Path(f))
            for f in (
                "audit124_effect.py",
                "audit124_repeat.py",
                "g81_settlement.py",
                "joyrm/settled30.py",
            )
        },
        "actions": [
            {
                k: [
                    sum(row[k] for row in observed[i : REPS * n : n]),
                    sum(row[k] for row in observed[REPS * n + i :: n]),
                ]
                for k in observed[0]
            }
            for i in range(n)
        ],
    }


if __name__ == "__main__":
    Path("results/graph124-effect.json").write_text(encode(evidence()) + "\n")
