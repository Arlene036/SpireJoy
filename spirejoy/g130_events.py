"""Evaluate longitudinal behavior on authenticated battle logs, with no policy feedback."""

import json
import sys
import zlib
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()
import g127_events as prev
import g130_play as play
from g26_eval import encode
from g129_bridge import receipt
from g129_scale import summarize
from joyrm.settled30 import credit, window
from v8_collect import digest

prior = prev.origin


def origin(key):
    x = prior(key)
    for f in ("g130_events.py", "g130_play.py", "g129_bridge.py", "g129_scale.py"):
        x["inputs"][f] = digest(Path(f))
    return x


def measure(job):
    k, h, s, *_ = job
    result = original(job)
    d = json.loads(zlib.decompress(play.path(k, h, s).read_bytes()))
    battles = list(d["bosses"].values())
    values = [
        (b["room"] == "boss", credit(b, limit=window(b, True))[0]) for b in battles
    ]
    detailed = summarize(values)
    r = result[2]
    if abs(detailed["J"] - r["J"]) > 1e-8:
        raise ValueError("run score mismatch")
    for key, value in detailed.items():
        r["metrics_" + key] = value
    local = Counter()
    for b in battles:
        local.update(receipt(b))
        stage = str(b["act"])
        r["fights_" + stage] += 1
        r["clears_" + stage] += int(b["cleared"])
        r["manual_" + stage] += sum(
            e[0] == "play" and not e[3] for _, (_, _, _, e) in b["events"]
        )
    for key, value in local.items():
        r["bridge_" + key] += value
        r["bridge_" + key + "_runs"] += int(value > 0)
    return result


def install_scope():
    patch.multiple(prev, play=play, origin=origin, measure=measure).start()
    prev.scope().start()


original = prev.measure
if __name__ in ("__main__", "__mp_main__"):
    install_scope()
    if __name__ == "__main__":
        for k in sys.argv[2:]:
            if k == "report":
                Path("results/graph130-events.json").write_text(
                    encode(prev.report()) + "\n"
                )
            else:
                prev.instrument.one(k, int(sys.argv[1]))
