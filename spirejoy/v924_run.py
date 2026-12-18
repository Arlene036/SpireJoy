"""Compare hard and diminishing interaction credit on exactly the same rollouts."""

import fcntl
import json
from pathlib import Path

from v9_collect import ROOT
from v99_draft import run as transfer
from v910_collect import SECOND
from v915_run import ROLLS, run, verify
from v921_run import write
from v922_run import check_counts, compare
from v922_window import training
from v923_run import NAME as ANCHOR
from v923_run import OUT as PREV
from v923_run import PREV as BASE
from v923_run import matched as verify_labels
from v923_run import validation
from v924_curve import measure

NAME = "V9.24"
OUT = Path("runs/v924")
KEYS = (("score_effect_sum", "pairs_effect"), ("score_curve_sum", "pairs_curve"))


def check_previous():
    verify(PREV, verify_labels, BASE)


def wait_for_eval():
    # The comparator's immutable weights may be ready before its evaluation.
    # Never consume partial panels or wait for a process holding our own lock.
    print("checking control evaluation", flush=True)
    with (PREV / "fit.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        if not all(
            (PREV / f).is_file()
            for f in ("effects.complete", "usage.complete", "complete", "effects.json")
        ):
            raise ValueError("comparator evaluation incomplete")
        check_previous()


def matched(a, b):
    compare(a, b, modes=("mean_effect", "mean_curve"))


def relabel(table):
    return training(table, observe=measure, pair_keys=tuple(k[1] for k in KEYS))


def finish(out):
    table = json.loads((ROOT / "calibration.json").read_text())
    data = relabel(table)
    check_counts(data, PREV, out, keys=KEYS)
    transfer(
        PREV / "V9",
        out / "V9",
        out,
        second=SECOND,
        second_folder=ROLLS / "B",
        first_folder=ROLLS / "A",
        boss_pool="mean_curve",
        tail=True,
    )
    evaluation = validation(
        out,
        table,
        name=NAME,
        anchor=ANCHOR,
        prev=PREV,
        ref_file="effects.json",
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
        previous=(PREV, ANCHOR, "mean_effect", check_previous),
        wait_for_eval=wait_for_eval,
        finalize=finish,
    )
