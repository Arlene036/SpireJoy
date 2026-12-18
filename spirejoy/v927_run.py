"""V9.27 tests base-score aggregation alone against the V9.24 control."""

import json
from pathlib import Path

from v9_collect import ROOT
from v99_draft import run as transfer
from v910_collect import SECOND
from v915_run import ROLLS, run, verify
from v921_run import write
from v922_run import check_counts, compare
from v922_window import training
from v923_run import validation
from v924_run import NAME as ANCHOR
from v924_run import OUT as PREV
from v924_run import PREV as BASE
from v924_run import matched as verify_control
from v927_blend import measure

NAME = "V9.27"
OUT = Path("runs/v927")
KEYS = (("score_curve_sum", "pairs_curve"), ("score_blend_sum", "pairs_blend"))


def matched(a, b):
    compare(a, b, modes=("mean_curve", "mean_blend"))


def relabel(table):
    data = training(table, observe=measure, pair_keys=tuple(k[1] for k in KEYS))
    control = json.loads((PREV / "curve.json").read_text())["training"]
    for batch, by_role in data.items():
        for role, rows in by_role.items():
            old = control[batch][role]
            for region in ("parents", "suffixes"):
                for k in ("runs", "wins", "encounters", "score_curve_sum"):
                    if old[region][k] != rows[region][k]:
                        raise ValueError("changed control returns or coverage")
            for k in ("options", "menus", "pairs_curve"):
                if old["comparisons"][k] != rows["comparisons"][k]:
                    raise ValueError("changed control comparison grid")
    return data


def check_previous():
    if not (PREV / "curve.complete").is_file():
        raise ValueError("missing curve control")
    verify(PREV, verify_control, BASE)
    table = json.loads((ROOT / "calibration.json").read_text())
    data = relabel(table)
    path = OUT / "relabel.json"
    if path.exists() and json.loads(path.read_text()) != data:
        raise ValueError("changed labels on resume")
    write(path, data)


def finish(out):
    table = json.loads((ROOT / "calibration.json").read_text())
    data = relabel(table)
    if json.loads((out / "relabel.json").read_text()) != data:
        raise ValueError("labels changed during fit")
    check_counts(data, PREV, out, keys=KEYS)
    transfer(
        PREV / "V9",
        out / "V9",
        out,
        second=SECOND,
        second_folder=ROLLS / "B",
        first_folder=ROLLS / "A",
        boss_pool="mean_blend",
        tail=True,
    )
    evaluation = validation(
        out,
        table,
        name=NAME,
        anchor=ANCHOR,
        prev=PREV,
        ref_file="curve.json",
        observe=measure,
        keys=("curve", "blend"),
    )
    write(out / "blend.json", {"training": data, "evaluation": evaluation})
    (out / "blend.complete").write_text("ok\n")


if __name__ == "__main__":
    run(
        OUT,
        NAME,
        matched,
        boss_pool="mean_blend",
        previous=(PREV, ANCHOR, "mean_curve", check_previous),
        eval_jobs=2,
        finalize=finish,
    )
