"""Keep evaluation starts disjoint. Verify tensors and the policy used to collect rollouts."""

import json
from pathlib import Path

from g26_eval import identity
from g61_policy import info as earlier
from g61_policy import path as cold
from g61_stages import FOLDERS
from g62_widen import LAST, WIDE, hashes
from g63_front import BANK, FINAL, THIRD
from g64_mix import BIN
from g64_pilot import BASE
from v8_collect import digest

STEPS = 48
REGIMES = {
    "full": ("both", "draft"),
    "unit": ("both", "unit"),
    "win": ("both", "draft"),
    "plain": ("one", "draft"),
}
FRESH = 168500000
TEST = [b + i for b in (169100000, 169300000, 169500000, 169700000) for i in range(250)]


def parent(arm):
    if arm in ("win",):
        return cold("victory")
    if arm in (*REGIMES, "base"):
        return FOLDERS["strict"]
    raise ValueError(arm)


def path(arm, i=STEPS):
    if arm == "base":
        return parent(arm)
    return BASE / arm / f"step{i}"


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
                        "g64_policy.py",
                        "g64_mix.py",
                        "g64_pilot.py",
                        "g63_ppo.py",
                        "g63_front.py",
                        "g63_bank.py",
                        "g64_schedule.py",
                        "g64_collect.py",
                        "g64_play.py",
                        "g63_mix.py",
                        "g63_policy.py",
                        "g64_train.py",
                        "GRAPH64_PLAN.md",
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
        or m["weights"]["0"] != identity(parent(arm))
        or m["prefix"] != digest(parent(arm) / "scratch.pt")
        or (
            arm in ("win",)
            and earlier("victory")["weights"]["264"] != m["weights"]["0"]
        )
    ):
        raise ValueError("bad training manifest")
    for i in (0, 16, STEPS):
        if m["weights"][str(i)] != identity(path(arm, i)) or m["tensors"][
            str(i)
        ] != digest(path(arm, i) / "scratch.pt"):
            raise ValueError("changed actor")
    return m
