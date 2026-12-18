"""Reward-only checks. Frozen before reading the Judge policy's play logs."""

import gzip
import json
from collections import Counter
from itertools import combinations
from statistics import mean

import chord_extend as repeat
import junction_collect as first
from joyrm import RewardModel
from joyrm.evidence import checks
from junction_data import load


def presence(game, sheet):
    results = checks(game, sheet)["profiles"].get(sheet["strongest"])
    if results is None:
        return 0, 0
    return results["anchor_fights"], results["all_roles_fights"]


def summary(pairs):
    wins = [(g, s) for g, s in pairs if g["won"]]
    if not wins:
        return {"wins": 0}
    seen = [presence(g, s) for g, s in wins]
    return {
        "wins": len(wins),
        "mean": {
            key: mean(s[key] for _, s in wins)
            for key in ["build", "combat", "joy", "reward"]
        },
        "strongest": Counter(s["strongest"] or "none" for _, s in wins),
        "anchor_seen": sum(n > 0 for n, _ in seen),
        "whole_group_seen": sum(p > 0 for _, p in seen),
        "both_groups_seen": sum(p == 2 for _, p in seen),
        "at_least_07": sum(s["joy"] >= 0.7 for _, s in wins),
        "high_build_low_play": sum(
            s["build"] >= 0.7 and s["combat"] < 0.3 for _, s in wins
        ),
        "high_without_anchor": sum(
            s["joy"] >= 0.7 and n == 0
            for (g, s), (n, _) in zip(wins, seen, strict=True)
        ),
        "by_size": {
            label: {"wins": len(v), "build": mean(v) if v else None}
            for label, v in [
                ("below_30", [s["build"] for g, s in wins if len(g["deck"]) < 30]),
                ("at_least_30", [s["build"] for g, s in wins if len(g["deck"]) >= 30]),
            ]
        },
    }


def observe(start, values, role, logs):
    rm = RewardModel()
    pairs = []
    for row, g in zip(start, logs, strict=True):
        receipt = rm.evaluate(g)
        pairs.append((g, receipt))
        if row["win"] != g["won"]:
            raise ValueError("mismatched panel")
        for key in ("build", "combat", "joy"):
            row[key + "_win"] = receipt[key] if g["won"] else 0.0
        row["payout"] = receipt["reward"]
    values["reward_model"] = summary(pairs)


def held(rm=None, aggregate=summary):
    # Each comparison holds the menu and simulator stream fixed.
    rm = rm or RewardModel()
    data = load(check=True)
    more = repeat.more(load(), held=True)
    games = []
    stats = Counter()
    for m in data:
        key = m["key"]
        parts = [(first.OUT, first.TRAIN_REPS, 0)]
        if key in more:
            parts.append((repeat.OUT, repeat.EXTRA, first.TRIALS))
        index = 0
        for folder, skip, offset in parts:
            with gzip.open(folder / (key + ".gz")) as f:
                next(f)
                arms = [
                    json.loads(line) if j >= skip * m["n"] else None
                    for j, line in enumerate(f)
                ]

            for i in range(skip, len(arms) // m["n"]):
                group = []
                stats["streams"] += 1
                for j in range(m["n"]):
                    g = arms[i * m["n"] + j]
                    if (
                        g["fork"] != [m["idx"], m["act"], i + offset, j, m["n"]]
                        or g["won"] != (m["outcomes"] + more.get(key, []))[index][j][0]
                    ):
                        raise ValueError("bad held stream")
                    sheet = rm.evaluate(g)
                    games.append(({k: g[k] for k in ("deck", "won", "bosses")}, sheet))
                    if g["won"]:
                        group.append(sheet)
                    elif sheet["reward"]:
                        raise ValueError("paid for loss")
                index += 1
                stats["multiple_wins"] += len(group) > 1
                for a, b in combinations(group, 2):
                    stats["joint_wins"] += 1
                    for field in ("build", "combat", "joy", "realized"):
                        if field not in a:
                            continue
                        gap = abs(a[field] - b[field])
                        stats[field + "_different"] += gap > 1e-9
                        stats[field + "_gap_01"] += gap >= 0.1
    if len(games) != 432 or stats["streams"] != 108:
        raise ValueError("incomplete held panel")
    return {"branches": len(games), "comparisons": stats, "audit": aggregate(games)}


if __name__ == "__main__":
    print(json.dumps(held(), indent=2))
