"""Separate within-win score changes from the effect of gaining and losing wins."""

import json
import math
from collections import Counter

from v9_collect import ACTOR, ROLES, ROOT, digest, read, weights
from v914_cross import PANELS
from v914_splits import sensitivity, snapshot
from v921_run import NAME, OUT, PREV, write


def decompose(before, after, split):
    changes = sensitivity(before, after, split)
    by_outcome = {
        (1, 1): "common_wins",
        (0, 1): "gained",
        (1, 0): "lost",
        (0, 0): "neither",
    }
    buckets = {label: [] for label in by_outcome.values()}
    for ((w0, x0), _, _), ((w1, x1), _, _) in zip(before, after, strict=True):
        if (w0, w1) not in by_outcome or not (0 <= x0 <= w0 and 0 <= x1 <= w1):
            raise ValueError("scores must be win-weighted")
        buckets[by_outcome[w0, w1]].append(x1 - x0)
    changes["same_reward_history"] = sum(
        a[1] == b[1] for a, b in zip(before, after, strict=True)
    )
    changes["same_final_deck"] = sum(
        a[2] == b[2] for a, b in zip(before, after, strict=True)
    )
    changes["outcomes"] = {
        outcome: {
            "count": len(deltas),
            "increased": sum(x > 0 for x in deltas),
            "decreased": sum(x < 0 for x in deltas),
            "contribution_per_start": math.fsum(deltas) / len(before),
        }
        for outcome, deltas in buckets.items()
    }
    return changes


def timing(game):
    """Window coverage only, independent of card identity and of model selection."""
    if not game["won"]:
        return Counter()
    counts = Counter(wins=1)
    for boss in game["bosses"].values():
        turns = [
            turn
            for _, (turn, _, _, event) in boss["events"]
            if event[0] == "play" and not event[3]
        ]
        late = sum(t > 8 for t in turns)
        counts.update(
            fights=1,
            manual_plays=len(turns),
            late_manual_plays=late,
            fights_with_late_play=int(late > 0),
        )
    counts["wins_with_late_play"] = int(counts["late_manual_plays"] > 0)
    return counts


def run():
    table = json.loads((ROOT / "calibration.json").read_text())
    evaluation = json.loads((OUT / "boss.json").read_text())["evaluation"]
    starts = [s for _, seeds in PANELS for s in seeds]
    if len(set(starts)) != len(starts):
        raise ValueError("duplicate starts")
    report = {}
    for role in ROLES:
        arms = []
        windows = {}
        for root, policy in [(PREV, "V9.14"), (OUT, NAME)]:
            rows = []
            windows[policy] = Counter()
            for panel, seeds in PANELS:
                folder = root / ("eval" if panel == "first" else f"repeat/{policy}")
                manifest = [
                    "eval",
                    digest(ACTOR),
                    *map(digest, weights(root / "V9")),
                    list(seeds),
                ]
                if json.loads((folder / "config.json").read_text()) != manifest:
                    raise ValueError("unexpected panel")
                for seed in seeds:
                    (game,) = read(folder / f"{role}-{seed}.gz")
                    rows.append(snapshot(game, table, role))
                    windows[policy].update(timing(game))
            reference = evaluation[role]["policies"][policy]
            if reference["wins"] != sum(r[0][0] for r in rows) or not math.isclose(
                reference["mean_per_start"],
                math.fsum(r[0][1] for r in rows) / len(rows),
            ):
                raise ValueError("unexpected reference values")
            arms.append(rows)
        report[role] = decompose(*arms, len(PANELS[0][1]))
        report[role]["boss_window"] = windows
    return report


if __name__ == "__main__":
    write(OUT / "pairs.json", run())
