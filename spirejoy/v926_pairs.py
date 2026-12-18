"""Post-freeze paired diagnostics on observed build decisions. No policy changes."""

import json
import math
from collections import Counter
from pathlib import Path

from v9_collect import PANEL, ROLES, ROOT, digest, read, weights
from v924_curve import measure


def build_record(game):
    """Discard global decision offsets, which vary with combat length."""
    return [
        (act, floor, offers, choice) for act, floor, offers, choice, _ in game["picks"]
    ]


def record(a, b, table, role, counts):
    if any(
        g["start"] or {"fork", "explore", "suffix_law"}.intersection(g) for g in (a, b)
    ):
        raise ValueError("natural starts only")
    first, second = [measure(g, table, role)[1] for g in (a, b)]
    delta = second - first
    counts.update(
        starts=1,
        wins_control=int(a["won"]),
        wins_trial=int(b["won"]),
        score_curve_control=first,
        score_curve_trial=second,
        delta_sum=delta,
    )
    if not a["won"] or not b["won"]:
        return
    same_draft = build_record(a) == build_record(b)
    same_deck = sorted(a["deck"]) == sorted(b["deck"])
    same_boss = {k: v["boss"] for k, v in a["bosses"].items()} == {
        k: v["boss"] for k, v in b["bosses"].items()
    }
    for k, flag in (
        ("shared", True),
        ("same_reward_menus_and_choices", same_draft),
        ("same_deck", same_deck),
        ("same_deck_boss_and_rewards", same_draft and same_deck and same_boss),
    ):
        if flag:
            counts[k] += 1
            counts[k + "_delta_sum"] += delta
            counts[k + "_better"] += int(delta > 1e-10)
            counts[k + "_worse"] += int(delta < -1e-10)


def run():
    from v9_collect import ACTOR
    from v95_repeat import NEW

    out = Path("runs/v926")
    table = json.loads((ROOT / "calibration.json").read_text())
    reference = json.loads((out / "curve.json").read_text())["evaluation"]
    if not (out / "curve.complete").is_file() or len(set(PANEL) | set(NEW)) != 96:
        raise ValueError("incomplete or overlapping panels")
    report = {}
    for role in ROLES:
        report[role] = {}
        overall = Counter()
        for panel, ids in (("first", PANEL), ("repeat", NEW)):
            dirs = []
            for version in ("24", "26"):
                p = Path("runs/v9" + version)
                folder = (
                    p / "eval" if panel == "first" else p / "repeat" / ("V9." + version)
                )
                cfg = json.loads((folder / "config.json").read_text())
                if cfg != [
                    "eval",
                    digest(ACTOR),
                    *map(digest, weights(p / "V9")),
                    list(ids),
                ]:
                    raise ValueError("inconsistent actors or validation starts")
                dirs.append(folder)
            c = Counter()
            for i in ids:
                a, b = [read(folder / f"{role}-{i}.gz") for folder in dirs]
                if len(a) != 1 or len(b) != 1:
                    raise ValueError("unexpected trajectory count")
                record(a[0], b[0], table, role, c)
            overall.update(c)
            report[role][panel] = c
        for key, label in (("control", "V9.24"), ("trial", "V9.26")):
            target = reference[role]["policies"][label]
            if overall["wins_" + key] != target["wins"] or not math.isclose(
                overall["score_curve_" + key], target["score_curve_sum"], abs_tol=1e-9
            ):
                raise ValueError("inconsistent paired totals")
        report[role]["overall"] = overall
    return report


if __name__ == "__main__":
    from v921_run import write

    write(Path("runs/v926/panels.json"), run())
