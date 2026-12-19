"""Audit the two event readers on raw matched runs, preserving every action."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from g11_eval import wait_for
from g16_overlap import PACKAGE, check
from g16_run import OUT, ROLES, TEST, read, write
from joy17_rewards import isolated
from joyrm.joy17 import Joy17RewardModel
from joyrm.realized import timeline


def crossings(boss):
    live = []
    out = Counter()
    for i, (_, _, _, event) in boss["events"]:
        if event[0] == "play":
            live.append((event[1], i))
        if event[0] != "finish":
            continue
        for j in range(len(live) - 1, -1, -1):
            if live[j][0] == event[1]:
                if j != len(live) - 1:
                    out["overlaps"] += 1
                live.pop(j)
                break
        else:
            raise ValueError("finish without a play")
    if live:
        raise ValueError("play without a finish")
    return out["overlaps"]


def run():
    check()
    judge = Joy17RewardModel()
    audit = {}
    normal = []
    fixed = []
    openings = set()
    for k in ("zero", "standard", "off", "win", "guide", "aligned"):
        for role in ROLES:
            audit[k + "-" + role] = issues = Counter(runs=0, wins=0, overlaps=0)
            for seed in TEST:
                path = OUT / "test" / k / f"{role}-{seed}.gz"
                wait_for(path)
                (row,) = read(path)
                row.pop("kg")
                n = sum(crossings(x) for x in row["bosses"].values())
                if n:
                    for b in row["bosses"].values():
                        seq, plays = timeline(b)
                        if any(seq[p.end][1][-1][1] != p.uid for p in plays.values()):
                            raise ValueError("wrong close")
                    issues.update(runs=1, wins=int(row["won"]), overlaps=n)
                    openings.add((role, seed))
                    fixed.append(row)
                elif seed in TEST[:4]:
                    normal.append(row)
            print(k, role, issues, flush=True)
    games = normal + fixed
    after = [
        json.loads(line)
        for line in subprocess.check_output(
            [sys.executable, "-I", "-S", PACKAGE.resolve()],
            text=True,
            input="".join(json.dumps(x) + "\n" for x in games),
        ).splitlines()
    ]
    if after[: len(normal)] != isolated(normal):
        raise ValueError("ordinary event scores changed")
    if json.loads(json.dumps([judge.evaluate(g) for g in games])) != after:
        raise ValueError("standalone score mismatch")
    write(
        Path("results/graph16-overlaps.json"),
        {
            "checked": len(TEST) * len(audit),
            "unchanged_examples": len(normal),
            "overlapping_runs": len(fixed),
            "distinct_openings": len(openings),
            "groups": audit,
        },
    )


if __name__ == "__main__":
    run()
