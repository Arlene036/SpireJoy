"""Keep the battle receipt definition unchanged across all four losses."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g131_events as audit
import g132_play as play
from g26_eval import encode
from v8_collect import digest

original = audit.origin


def origin(k):
    r = original(k)
    for p in ("g132_play.py", "g132_events.py"):
        r["inputs"][p] = digest(Path(p))
    return r


if __name__ in ("__main__", "__mp_main__"):
    patch.multiple(audit, play=play, origin=origin).start()
    audit.install_scope()
    if __name__ == "__main__":
        for k in sys.argv[2:] or [*play.ARMS, "report"]:
            if k == "report":
                Path("results/graph132-events.json").write_text(
                    encode(audit.base.prev.report()) + "\n"
                )
            else:
                audit.base.prev.instrument.one(k, int(sys.argv[1]))
