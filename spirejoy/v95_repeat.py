"""Preassigned independent starts for the Build-head step-size comparison."""

import fcntl
import json
from time import monotonic

from v9_collect import CAL, PANEL, PARENT, TEST, collect, weights
from v91_collect import STARTS as OLD
from v93_context import STARTS
from v95_run import BASE, MODEL, OUT

NEW = range(96650000, 96650048)
DEST = OUT / "repeat"


def check_panel():
    if (
        any(set(NEW).intersection(split) for split in [CAL, PANEL, TEST, OLD, STARTS])
        or len(NEW) != 48
    ):
        raise ValueError("unexpected validation panel")
    if not (OUT / "evaluated").exists():
        raise ValueError("missing paired result")


def run():
    from v9_eval import report
    from v9_run import done

    check_panel()
    trials = {}
    for k, m in [("V9.4", BASE), ("V9.5", MODEL), ("V8-B", PARENT)]:
        if m != PARENT and not done(m):
            raise ValueError("missing arm")
        trials[k] = collect(DEST / k, weights(m), NEW, "eval", 5)
    if (
        len({json.loads((DEST / k / "config.json").read_text())[1] for k in trials})
        != 1
    ):
        raise ValueError("mismatched evaluator")
    report(trials, DEST / "paired", anchor="V9.4")
    (DEST / "evaluated").write_text("ok\n")


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    with (DEST / "repeat.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (DEST / "evaluated").exists():
            start = monotonic()
            run()
            print("elapsed", monotonic() - start, flush=True)
