"""Change just the winning restart pools for a paired curriculum test."""

import json
import sys
from collections import Counter
from pathlib import Path

import torch

from g26_eval import HEROES
from g64_schedule import buckets, get
from g65_policy import PRE
from g65_schedule import schedule
from g66_bank import FILE, results
from g66_train import BASE, learner, train
from v8_collect import digest

SLOTS = ("near", "prior", "entry", "inside")


def interleave(plan, pools, more):
    count = Counter()
    used = Counter()
    for i in range(PRE, len(plan)):
        for j, (h, s, k, cut, sw) in enumerate(plan[i]):
            if k not in SLOTS:
                continue
            key = h, k
            options = sorted(set(more.get(key, {})) - set(pools[key]))
            idx = count[key]
            count[key] += 1
            if not options or idx % 2 == 0:
                continue
            pos = idx // 2
            opening = options[pos % len(options)]
            choices = more[key][opening]
            selected = choices[(pos // len(options)) % len(choices)]
            plan[i][j] = (h, opening, k, selected, sw)
            used[h] += 1
    return plan, {h: used[h] for h in HEROES}


def broaden(pools):
    p = Path("results/graph66-bank.json")
    report = json.loads(p.read_text())
    if report["bank"] != digest(FILE) or report["source"] != digest(
        Path("g66_bank.py")
    ):
        raise ValueError("restart bank drift")
    return interleave(schedule(pools), pools, buckets([], results()))


def main(k, n):
    arm = {"broad": "full", "bwin": "win"}[k]
    plan, changes = broaden(get())
    if not any(changes.values()):
        raise ValueError("no additional winning openings, keep original")
    src = BASE / arm
    net, opt = learner(arm)
    net.load_state_dict(torch.load(src / "step64/scratch.pt", weights_only=True))
    opt.load_state_dict(torch.load(src / "adam.pt", weights_only=True))
    manifest = {
        "parent": arm,
        "adam": digest(src / "adam.pt"),
        "changed": changes,
        "bank": digest(FILE),
        "source": digest(Path(__file__)),
        "plan": digest(Path("GRAPH66_EXTRA.md")),
    }
    train(k, arm, plan, net, opt, n, PRE, manifest)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
