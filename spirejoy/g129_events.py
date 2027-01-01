"""Check full terminal credit and delayed effects with the published battle instrument."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g125_events as instrument
import g127_events as analysis
import g129_play as play
from g26_eval import encode
from v8_collect import digest

prior = analysis.origin


def origin(k):
    v = prior(k)
    for f in ("g129_events.py", "g129_play.py"):
        v["inputs"][f] = digest(Path(f))
    return v


def scope():
    return patch.multiple(analysis, play=play, origin=origin)


def report():
    with scope():
        return analysis.report()


if __name__ == "__mp_main__":
    scope().start()
    analysis.scope().start()
elif __name__ == "__main__":
    with scope(), analysis.scope():
        for k in sys.argv[2:]:
            if k == "report":
                Path("results/graph129-events.json").write_text(encode(report()) + "\n")
            else:
                instrument.one(k, int(sys.argv[1]))
