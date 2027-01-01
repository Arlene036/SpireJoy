"""Run the frozen longitudinal evidence instrument on this trial's fresh logs."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g125_events as instrument
import g126_play as play
from g26_eval import encode
from v8_collect import digest

prior = instrument.origin


def origin(k):
    x = prior(k)
    for f in ("g126_events.py", "g126_play.py"):
        x["inputs"][f] = digest(Path(f))
    return x


def scope():
    return patch.multiple(
        instrument,
        origin=origin,
        **{
            k: getattr(play, k)
            for k in ("ARMS", "BASE", "PAIRS", "TEST", "file", "path", "read")
        },
    )


def report():
    with scope():
        return instrument.report()


if __name__ == "__mp_main__":
    scope().start()
elif __name__ == "__main__":
    with scope():
        for k in sys.argv[2:] or play.ARMS:
            if k == "report":
                Path("results/graph126-events.json").write_text(encode(report()) + "\n")
            else:
                instrument.one(k, int(sys.argv[1]))
