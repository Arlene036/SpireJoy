"""Explore a terminal accumulation alternative in a separate training arm."""

import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g89_collect
import g97_joint as joint
import g102_train as trainer
import g105_train as core
from g92_policy import Practice
from g105_bank import BASE, TEST
from joyrm.banked105 import evaluate
from v8_collect import digest


def sources(_):
    return core.sources("full") | {
        k: digest(Path(k))
        for k in [
            "g105_additional.py",
            "GRAPH105_ADDENDUM.md",
            "joyrm/banked105.py",
            "joyrm/paired103.py",
        ]
    }


def conflict(data):
    counts = {}
    for m, seq in data:
        for r in seq:
            if "branches" not in r:
                continue
            opts = r["branches"]
            for v in opts:
                if (
                    abs(
                        sum(a["joy"] for a in v["streams"]) / len(v["streams"])
                        - v["joy"]
                    )
                    > 1e-8
                ):
                    raise ValueError("mismatched fork reward")
            if not r["is_combat"]:
                continue
            c = counts.setdefault(m["hero"], Counter())
            items = [a["streams"][0] for a in opts]
            if {x["next_clear"] for x in items} != {0, 1}:
                continue
            c.update(split=1)
            for key in ("original", "joy"):
                high = [
                    max(x[key] + x["won"] for x in items if x["next_clear"] == z)
                    for z in (0, 1)
                ]
                c[key + "_loss"] += int(high[0] > high[1] + 1e-7)
                c[key + "_tie"] += int(abs(high[0] - high[1]) <= 1e-7)
    return counts


class Audited(Practice):
    def learn(self, data, i):
        return dict(super().learn(data, i), reward_comparison=conflict(data))


def fit(n):
    plan = core.schedule("full")
    with (
        patch.object(g89_collect, "evaluate", evaluate),
        patch.multiple(
            trainer,
            BASE=BASE,
            TEST=TEST,
            NEW=("banked",),
            route=lambda e, _: core.base_route(e, "full"),
            schedule=lambda _: plan,
            Practice=Audited,
            sources=sources,
        ),
        patch.object(joint, "jobs", core.make_jobs("full", plan)),
    ):
        trainer.run("banked", n)


if __name__ == "__main__":
    fit(int(sys.argv[1]))
