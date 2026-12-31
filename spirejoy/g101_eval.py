"""Use the paired evaluator with the current suite in parent and worker processes."""

import sys
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
from g101_play import ARMS, BASE, TEST, settings, stamp


def binding():
    return patch.multiple(
        runner, BASE=BASE, ARMS=ARMS, TEST=TEST, settings=settings, stamp=stamp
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
