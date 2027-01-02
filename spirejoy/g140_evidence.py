"""Audit consecutive high-scoring clears without training on the new diagnostic."""

import json
import sys
import zlib
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g134_evidence as prior
import g140_play as play
from g26_eval import encode
from joyrm.reuse140 import observe
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

KEYS = play.NAMES
base_scripts = prior.scripts


def scripts():
    return base_scripts() | {
        f: digest(Path(f))
        for f in (
            "g140_evidence.py",
            "g140_play.py",
            "joyrm/settled30.py",
            "joyrm/reuse140.py",
        )
    }


def sustained(scores):
    """Only neighboring wins within a single act, including the final fight."""
    high = lambda item: item[1] and item[2] >= 0.70
    pairs = [x[0] for x, y in pairwise(scores) if x[0] == y[0] and high(x) and high(y)]
    return {
        "pair_high": int(bool(pairs)),
        "second_pair_high": int(2 in pairs),
        "last_high": int(bool(scores) and scores[-1][2] >= 0.70),
        "last_two_high": int(
            len(scores) > 1 and all(r[2] >= 0.70 for r in scores[-2:])
        ),
    }


def measure(job):
    h, s, c = prior.measure(job)
    g = json.loads(zlib.decompress(play.path(job[0], h, s).read_bytes()))
    b = g["bosses"]
    scores = [
        (r["act"], r["cleared"], scalar(credit(r, limit=window(r, True))[0]))
        for r in (b[str(i)] for i in range(len(b)))
    ]
    if abs(sum(x[2] for x in scores) / max(1, len(scores)) - job[4]) > 1e-7:
        raise ValueError("unreconciled quality")
    c.update(sustained(scores))
    for battle in b.values():
        c["audit_fights"] += 1
        for tag in observe(battle):
            c["audit_fights_" + tag] += 1
            c["audit_runs_" + tag] = 1
            if battle["cleared"]:
                c["audit_win_" + tag] += 1
    return [h, s, c]


def save(tag, x):
    Path(f"results/graph140-{tag}.json").write_text(encode(x) + "\n")


def setup():
    patch.multiple(prior, play=play, KEYS=KEYS, scripts=scripts, save=save).start()
    prior.setup()
    patch.object(prior.audit.base.prev.instrument, "measure", measure).start()


if __name__ in ("__main__", "__mp_main__"):
    setup()
    if __name__ == "__main__":
        n = int(sys.argv[1])
        for k in sys.argv[2:] or [*play.ARMS, "report"]:
            if k == "report":
                prior.report()
            elif k in play.ARMS:
                prior.audit.base.prev.instrument.one(k, n)
                if k in KEYS:
                    prior.offers.collect(k, n)
            else:
                raise ValueError(k)
