"""Isolate Combat trace decay, keeping both boss credits and all forks fixed."""

import json
from pathlib import Path

from v9_collect import ROOT
from v915_run import run, verify
from v921_run import write
from v922_run import check_counts, compare
from v923_run import validation
from v924_curve import measure
from v924_run import KEYS, relabel
from v924_run import NAME as ANCHOR
from v924_run import OUT as PREV
from v924_run import PREV as BASE
from v924_run import matched as verify_labels

NAME = "V9.26"
OUT = Path("runs/v926")


def check_previous():
    if not (PREV / "curve.complete").is_file():
        raise ValueError("missing curve control")
    verify(PREV, verify_labels, BASE)


def matched(a, b):
    compare(a, b, modes=("mean_curve", "mean_curve"), combat_lams=(0.95, 1.0))
    for k in ("training", "training_A", "pairs_A"):
        if a[k] != b[k]:
            raise ValueError(f"changed outcome labels or coverage in {k}")
    for k in ("menus", "ranked", "pairs", "double_win_4x", "double_win_repeats"):
        if a["ranking"][k] != b["ranking"][k]:
            raise ValueError(f"changed ranking grid {k}")


def finish(out):
    table = json.loads((ROOT / "calibration.json").read_text())
    data = relabel(table)
    check_counts(data, PREV, out, keys=(KEYS[1], KEYS[1]))
    evaluation = validation(
        out,
        table,
        name=NAME,
        anchor=ANCHOR,
        prev=PREV,
        ref_file="curve.json",
        observe=measure,
        keys=("effect", "curve"),
    )
    write(out / "curve.json", {"training": data, "evaluation": evaluation})
    (out / "curve.complete").write_text("ok\n")


if __name__ == "__main__":
    run(
        OUT,
        NAME,
        matched,
        boss_pool="mean_curve",
        previous=(PREV, ANCHOR, "mean_curve", check_previous),
        combat_lam=1.0,
        finalize=finish,
    )
