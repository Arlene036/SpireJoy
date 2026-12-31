"""Use the paired evaluator with the current suite in parent and worker processes."""

import sys
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g67_eval
import g91_eval as runner
from g103_play import ARMS, BASE, TEST, settings, stamp
from joyrm.paired103 import battles, summaries


def dual(job, settings, actors):
    panel = {}

    def inspect(g, *, full):
        from joyrm.settled30 import evaluate

        row = evaluate(g, full=full)
        axes = battles(g)
        result = summaries(axes)
        if abs(row["joy"] - result["old"]) > 1e-8:
            raise ValueError("baseline mismatch")
        panel.update({k: result[k] for k in ("old", "full", "peak")})
        panel["pairs"] = max(0, len(axes) - 1)
        if len(axes) > 1:
            before = summaries(axes[:-1])
            panel["before"] = {k: before[k] for k in ("old", "full", "peak")}
        return row

    with patch.object(g67_eval, "evaluate", inspect):
        row = g67_eval.replay(job, settings, actors)
    if abs(row["complete_j"] - panel["old"]) > 1e-6:
        raise ValueError("different labels")
    return dict(row, paired103=panel)


def binding():
    return patch.multiple(
        runner,
        evaluate=dual,
        BASE=BASE,
        ARMS=ARMS,
        TEST=TEST,
        settings=settings,
        stamp=stamp,
    )


def read(k):
    with binding():
        return runner.read(k)


def file(k):
    return BASE / (k + ".jsonl")


if __name__ == "__mp_main__":
    # ProcessPoolExecutor imports the entry point for the lifetime of each child.
    binding().start()
elif __name__ == "__main__":
    with binding():
        for key in sys.argv[2:]:
            runner.play(key, int(sys.argv[1]))
