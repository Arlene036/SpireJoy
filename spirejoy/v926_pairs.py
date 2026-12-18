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


def run(control="24", trial="26", report_name="curve"):
    from v9_collect import ACTOR
    from v95_repeat import NEW

    out = Path("runs/v9" + trial)
    table = json.loads((ROOT / "calibration.json").read_text())
    reference = json.loads((out / f"{report_name}.json").read_text())["evaluation"]
    if (
        not (out / f"{report_name}.complete").is_file()
        or len(set(PANEL) | set(NEW)) != 96
    ):
        raise ValueError("incomplete or overlapping panels")
    report = {}
    for role in ROLES:
        report[role] = {}
        overall = Counter()
        for panel, ids in (("first", PANEL), ("repeat", NEW)):
            dirs = []
            for version in (control, trial):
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
        for key, label in (("control", "V9." + control), ("trial", "V9." + trial)):
            target = reference[role]["policies"][label]
            if overall["wins_" + key] != target["wins"] or not math.isclose(
                overall["score_curve_" + key], target["score_curve_sum"], abs_tol=1e-9
            ):
                raise ValueError("inconsistent paired totals")
        report[role]["overall"] = overall
    return report


if __name__ == "__main__":
    from argparse import ArgumentParser

    from v921_run import write

    parser = ArgumentParser()
    controls = {
        "26": "24",
        "27": "24",
        "28": "27",
        "29": "28",
        "30": "29",
        "31": "29",
        "32": "31",
        "33": "32",
        "34": "33",
        "35": "34",
    }
    parser.add_argument("--trial", choices=tuple(controls), default="26")
    target = parser.parse_args().trial
    data = run(controls[target], target, "curve" if target == "26" else "blend")
    write(Path(f"runs/v9{target}/panels.json"), data)
