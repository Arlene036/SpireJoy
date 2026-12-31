"""Apply the frozen four-trial diagnostic, then replay only changed top actions."""

import sys
from pathlib import Path
from unittest.mock import patch

import g114_recheck as recheck
import g114_transfer as test
from g26_eval import encode
from g116_play import ARMS, BASE, folder, stamp
from v8_collect import digest

RESULT = Path("results/graph116-transfer.json")
STREAM = 116370191
REPS = recheck.REPS
summary = recheck.summary


def report():
    with patch.multiple(test, ARMS=ARMS, folder=folder, stamp=stamp):
        t = test.report()
    t["wrapper"] = digest(Path(__file__))
    return t


def rerun(n):
    with patch.multiple(
        recheck,
        ARMS=ARMS,
        folder=folder,
        stamp=stamp,
        WORK=BASE / "recheck",
        STREAM=STREAM,
        RESULT=RESULT,
    ):
        return recheck.report(n)


if __name__ == "__main__":
    RESULT.write_text(encode(report()) + "\n")
    r = rerun(int(sys.argv[1]))
    Path("results/graph116-recheck.json").write_text(encode(r) + "\n")
    print(r["heroes"])
