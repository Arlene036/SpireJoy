"""Hold the sampler fixed while comparing 64 and 128 batches from the same random start."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g111_stages as stage
import g116_play as suite
from g26_eval import encode
from v8_collect import digest

RESULT = Path("results/graph116-stages.json")


def binding():
    return patch.multiple(stage, suite=suite, file=suite.file, matched=suite.read)


def report():
    with binding():
        return dict(stage.report(), source=digest(Path(__file__)))


def checkpoints():
    with binding():
        return stage.checkpoints()


if __name__ == "__mp_main__":
    binding().start()
    stage.binding().start()
elif __name__ == "__main__":
    with binding(), stage.binding():
        for k in stage.ARMS:
            stage.runner.play(k, int(sys.argv[1]))
    RESULT.write_text(encode(report()) + "\n")
