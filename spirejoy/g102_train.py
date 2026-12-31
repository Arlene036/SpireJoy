"""Continue joint training with paired combat curricula."""

import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g97_joint as parent
from g81_bank import BANK
from g81_reach import OUT as REACHED
from g92_policy import Practice
from g98_play import navdir
from g98_train import verify_counts
from g101_runner import BIN
from g102_play import BASE, NEW, TEST, configure, route
from g102_schedule import schedule
from v8_collect import digest

original_sources = parent.sources


def nav(_):
    return navdir("fixed")


def sources(k):
    with patch.object(parent, "navdir", nav):
        files = original_sources(k)
    names = [
        "GRAPH102_PLAN.md",
        "g102_train.py",
        "g102_schedule.py",
        REACHED,
        BANK,
        "g81_reach.py",
        "g81_bank.py",
        "g101_runner.py",
        "g101_screen.py",
        "g102_play.py",
        "g98_train.py",
        "g98_play.py",
        "g98_runner.py",
        "g84_policy.py",
        "g89_policy.py",
        "g92_policy.py",
        BIN,
        nav(k) / "training.json",
    ]
    return files | {str(p): digest(Path(p)) for p in names}


def run(k, n):
    if k not in NEW:
        raise ValueError(k)

    class Tutor(Practice):
        def learn(self, data, i):
            t = super().learn(data, i)
            counts = Counter()
            for _, seq in data:
                for r in seq:
                    counts.update(verify_counts(r, True))
            roots = {}
            for meta, seq in data:
                if (
                    not meta["kind"].startswith("lead")
                    or not seq
                    or "branches" not in seq[0]
                ):
                    continue
                r = seq[0]
                out = [v["streams"][0] for v in r["branches"]]
                if len(out) != r["n_classes"] or len(out) < 2 or not r["is_combat"]:
                    raise ValueError("bad combat intervention")
                roots[meta["hero"] + "/" + meta["kind"]] = {
                    "assisted": not meta["raw"],
                    "outcomes": [
                        [a["won"], a["joy"], a["next_clear"], a["local"]] for a in out
                    ],
                }
            if len(roots) != 4:
                raise ValueError("incomplete paired intervention")
            return dict(t, copies=counts, combat_roots=roots)

    with (
        patch.multiple(
            parent,
            BASE=BASE,
            schedule=lambda: schedule(k),
            TEST=TEST,
            NEW=NEW,
            route=route,
            configure=configure,
            Practice=Tutor,
            sources=sources,
            navdir=nav,
        ),
    ):
        parent.run(k, n)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
