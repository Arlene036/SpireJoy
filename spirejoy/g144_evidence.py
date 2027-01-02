"""Reconcile every new full game with the same battle and choice ledgers."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g140_evidence as audit
import g144_play as play
from g26_eval import encode
from v8_collect import digest

previous = audit.scripts


def scripts():
    return previous() | {
        p: digest(Path(p)) for p in ("g144_play.py", "g144_evidence.py")
    }


def save(tag, x):
    Path(f"results/graph144-{tag}.json").write_text(encode(x) + "\n")


if __name__ in ("__main__", "__mp_main__"):
    patch.multiple(
        audit, play=play, KEYS=play.NAMES, scripts=scripts, save=save
    ).start()
    audit.setup()
    if __name__ == "__main__":
        n = int(sys.argv[1])
        for k in sys.argv[2:] or [*play.ARMS, "report"]:
            if k == "report":
                audit.prior.report()
            elif k in play.ARMS:
                audit.prior.audit.base.prev.instrument.one(k, n)
                if k in play.NAMES:
                    audit.prior.offers.collect(k, n)
            else:
                raise ValueError(k)
