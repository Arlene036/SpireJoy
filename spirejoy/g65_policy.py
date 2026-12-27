"""Keep evaluation starts disjoint. Verify tensors and the policy used to collect rollouts."""

import json
from pathlib import Path

from g26_eval import identity
from g62_widen import LAST, WIDE, hashes
from g63_front import BANK, FINAL, THIRD
from g64_mix import BIN
from v8_collect import digest

BASE = Path("runs/g65")

PRE = 64
STEPS = 160
REGIMES = {k: ("one", "unit") for k in ("full", "mixed", "win", "bare")}
FRESH = 170100000
TEST = [b + i for b in (171100000, 171300000, 171500000, 171700000) for i in range(250)]


def path(arm, i=STEPS):
    if arm == "base":
        return path("full", PRE)
    return BASE / arm / f"step{i}"


def birth(arm):
    from g60_rows import policy

    actor = policy("unit")
    if arm == "bare":
        actor.edges.zero_()
    return actor


def source():
    return {
        **hashes(),
        **{
            str(p): digest(p)
            for p in (
                LAST,
                BANK,
                THIRD,
                FINAL,
                BIN,
                WIDE,
                *(
                    Path(n)
                    for n in (
                        "g65_policy.py",
                        "g65_ppo.py",
                        "g64_policy.py",
                        "g64_mix.py",
                        "g64_pilot.py",
                        "g63_ppo.py",
                        "g63_front.py",
                        "g63_bank.py",
                        "g64_schedule.py",
                        "g65_schedule.py",
                        "g64_collect.py",
                        "g64_play.py",
                        "g63_mix.py",
                        "g63_policy.py",
                        "g65_train.py",
                        "GRAPH65_PLAN.md",
                        "g62_policy.py",
                        "g62_schedule.py",
                        "g62_train.py",
                        "g62_collect.py",
                        "GRAPH62_PLAN.md",
                        "g60_rows.py",
                        "g27_train.py",
                        "g31_fresh.py",
                        "g26_model.py",
                        "joyrm/settled30.py",
                        "joyrm/scratch27.py",
                        "g61_strict.py",
                        "g62_bank.py",
                        "g62_expand.py",
                    )
                ),
            )
        },
    }


def info(arm):
    if arm not in REGIMES:
        raise ValueError(arm)
    root = BASE / arm
    m = json.loads((root / "training.json").read_text())
    if (
        m["arm"] != arm
        or m["source"] != source()
        or m["history"] != digest(root / "train.jsonl")
        or m["design"] != "menu65"
    ):
        raise ValueError("bad training manifest")
    for i in (0, 16, PRE, STEPS):
        if m["weights"][str(i)] != identity(path(arm, i)) or m["tensors"][
            str(i)
        ] != digest(path(arm, i) / "scratch.pt"):
            raise ValueError("changed actor")
    return m
