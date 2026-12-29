"""Run each matched transfer arm in its own process using the G90 Long harness."""

import argparse
from pathlib import Path
from unittest.mock import patch

import g89_collect
import g90_train
from g91_policy import Transfer, observed, with_local
from v8_collect import digest

BASE = Path("runs/g91")
NEW = ("shared", "full")
inherited = g90_train.sources


def sources():
    return {
        **inherited(),
        **{
            s: digest(Path(s))
            for s in (
                "g91_train.py",
                "g91_policy.py",
                "GRAPH91_PLAN.md",
                "g90_train.py",
                "g86_policy.py",
            )
        },
    }


def run(key, n):
    if key not in NEW:
        raise ValueError(key)
    # Fix the search at mode 35, even for the new "full" arm.
    configure = g90_train.configure

    def long(cmd, env, _):
        return configure(cmd, env, "long")

    local = key == "full"
    with (
        patch.object(g90_train, "configure", long),
        patch.object(g90_train, "sources", sources),
        patch.object(g90_train, "Tutor", Transfer),
        patch.object(g90_train, "joint", with_local if local else g90_train.joint),
        patch.object(
            g89_collect, "battle_label", observed if local else g89_collect.battle_label
        ),
    ):
        g90_train.run(key, n, BASE / key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=NEW)
    parser.add_argument("workers", type=int, default=4, nargs="?")
    args = parser.parse_args()
    run(args.key, args.workers)
