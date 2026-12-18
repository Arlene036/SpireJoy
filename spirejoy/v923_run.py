"""A matched joint update testing only persistent interaction attribution."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from v9_collect import PARENT, ROLES, ROOT, read
from v9_eval import paired
from v91_run import local_panel
from v95_repeat import DEST
from v96_repeat import existing
from v98_run import REFERENCE
from v99_draft import run as transfer
from v910_collect import SECOND
from v915_run import ROLLS, run, verify
from v921_run import write
from v922_run import NAME as ANCHOR
from v922_run import OUT as PREV
from v922_run import check_counts, compare
from v922_window import training
from v923_effect import measure

OUT = Path("runs/v923")
NAME = "V9.23"
KEYS = (("score_full_sum", "pairs_full"), ("score_effect_sum", "pairs_effect"))


def check_previous():
    if not (PREV / "windows.complete").is_file():
        raise ValueError("missing full-window control")
    verify(PREV, compare)


def matched(a, b):
    compare(a, b, modes=("mean_full", "mean_effect"))


def relabel(table):
    return training(table, observe=measure, pair_keys=tuple(k[1] for k in KEYS))


def validation(
    out,
    table,
    *,
    name=NAME,
    anchor=ANCHOR,
    prev=PREV,
    ref_file="windows.json",
    observe=measure,
    keys=("full", "effect"),
):
    specs = {
        "V8-B": (PARENT, REFERENCE / "reference/V8-B", DEST / "V8-B"),
        anchor: (prev / "V9", prev / "eval", prev / "repeat" / anchor),
        name: (out / "V9", out / "eval", out / "repeat" / name),
    }
    base = json.loads((prev / ref_file).read_text())["evaluation"]
    report = {}
    for role in ROLES:
        stats, vectors = {}, {}
        expected = None
        for label, (model, first, second) in specs.items():
            tasks = local_panel(model, first) + existing(second, model)
            ids = [s for r, s, _ in tasks if r == role]
            if (
                len(ids) != 96
                or len(set(ids)) != 96
                or (expected is not None and ids != expected)
            ):
                raise ValueError("unpaired evaluation")
            expected = ids
            counts = Counter()
            data = []
            for r, _, path in tasks:
                if r != role:
                    continue
                (game,) = read(path)
                if game["start"] or "fork" in game or "explore" in game:
                    raise ValueError("non-natural evaluation")
                before, after = observe(game, table, r, counts)
                data.append([int(game["won"]), before, after, len(game["deck"])])
            if label != name:
                old = base[role]["policies"][label]
                if counts["wins"] != old["wins"] or not math.isclose(
                    counts[f"score_{keys[0]}_sum"],
                    old[f"score_{keys[0]}_sum"],
                    abs_tol=1e-9,
                ):
                    raise ValueError("control score mismatch")
            stats[label] = dict(counts)
            vectors[label] = np.asarray(data)
        report[role] = {"policies": stats}
        for col, key in enumerate(keys, 1):
            a, b = [vectors[k][:, [0, col, 3]] for k in (name, anchor)]
            both = (a[:, 0] == 1) & (b[:, 0] == 1)
            ci = paired(a, b)
            report[role][key] = {
                "common_wins": int(both.sum()),
                "common_delta": float((a - b)[both, 1].mean()) if both.any() else None,
                "delta_per_win_95": ci["S_win"],
                "delta_per_start_95": ci["J"],
            }
    return report


def finish(out):
    table = json.loads((ROOT / "calibration.json").read_text())
    audit = relabel(table)
    check_counts(audit, PREV, out, keys=KEYS)
    transfer(
        PREV / "V9",
        out / "V9",
        out,
        second=SECOND,
        second_folder=ROLLS / "B",
        first_folder=ROLLS / "A",
        boss_pool="mean_effect",
        tail=True,
    )
    write(
        out / "effects.json", {"training": audit, "evaluation": validation(out, table)}
    )
    (out / "effects.complete").write_text("ok\n")


if __name__ == "__main__":
    run(
        OUT,
        NAME,
        matched,
        boss_pool="mean_effect",
        previous=(PREV, ANCHOR, "mean_full", check_previous),
        finalize=finish,
    )
