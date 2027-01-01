"""Use the established battle instrument and measure effects realized after turn eight."""

import json
import sys
import zlib
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g125_events as instrument
import g127_play as play
from g26_eval import encode
from g65_panel import paired
from g118_receipts import renewals
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_score import raw

prior = instrument.origin
original = instrument.measure


def origin(k):
    x = prior(k)
    for f in ("g127_events.py", "g127_play.py", "joyrm/scratch27.py"):
        x["inputs"][f] = digest(Path(f))
    return x


def after_eight(b):
    end = window(b, True)
    if end <= 8:
        return Counter()
    early = credit(b, limit=8)[0]
    full = credit(b, limit=end)[0]
    changes = Counter(
        long_fights=1,
        long_cleared=int(b["cleared"]),
        long_boss=int(b["room"] == "boss"),
        lift=scalar(full) - scalar(early),
        late_gain=int(scalar(full) > scalar(early) + 1e-9),
    )
    for name in ("chain", "reuse", "flow", "burst"):
        changes["first_late_" + name] = int(early[name] == 0 and full[name] > 0)
    if any(e[0] == "discard" for _, (_, _, _, e) in b["events"]):

        def count(k):
            return renewals(b["events"], raw(b, k, True))["paid118"]

        first, total = count(8), count(end)
        changes.update(
            late_renewal=int(total > first), first_late_renewal=int(total and not first)
        )
    return changes


def measure(job):
    k, h, s, *_ = job
    result = original(job)
    g = json.loads(zlib.decompress(play.path(k, h, s).read_bytes()))
    extra = Counter()
    for b in g["bosses"].values():
        extra.update(after_eight(b))
    for name in (
        "long_fights",
        "late_gain",
        "first_late_renewal",
        "first_late_chain",
        "first_late_reuse",
    ):
        extra[name + "_runs"] = int(extra[name] > 0)
    result[2].update(extra)
    return result


def scope():
    return patch.multiple(
        instrument,
        origin=origin,
        measure=measure,
        **{
            k: getattr(play, k)
            for k in ("ARMS", "BASE", "PAIRS", "TEST", "file", "path", "read")
        },
    )


def report():
    with scope():
        x = instrument.report()
    allrows = {
        k: json.loads((play.BASE / f"{k}-battles.json").read_text())["samples"]
        for k in play.ARMS
    }
    for h, scores in x["heroes"].items():
        for a, b in play.PAIRS:
            for name in (
                "late_gain_runs",
                "first_late_renewal_runs",
                "first_late_reuse_runs",
            ):
                scores["paired"][a + "-" + b][name] = paired(
                    [
                        u[2].get(name, 0) - v[2].get(name, 0)
                        for u, v in zip(allrows[a], allrows[b], strict=True)
                        if u[0] == h
                    ]
                )
    return x


if __name__ == "__mp_main__":
    scope().start()
elif __name__ == "__main__":
    with scope():
        for k in sys.argv[2:] or play.ARMS:
            if k == "report":
                Path("results/graph127-events.json").write_text(encode(report()) + "\n")
            else:
                instrument.one(k, int(sys.argv[1]))
