"""Audit consecutive clears and repeatable resource use without changing reward."""

import json
import sys
import zlib
from collections import Counter
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()
import g130_events as base
import g131_play as play
from g26_eval import encode
from g91_receipts import loops
from g118_receipts import renewals
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def origin(k):
    d = base.origin(k)
    for name in ("g131_play.py", "g131_events.py"):
        d["inputs"][name] = digest(Path(name))
    return d


def evidence(b, h):
    graph = raw(b, window(b, True), True)
    seq, plays = timeline(b)
    paid = {i for idx, i, n in graph["ledger"] if n > 0 and seq[idx][1][3][0] == "hit"}
    # Energy provenance uses the existing within-turn lots. Count an attributed spend once.
    funded = {
        i
        for i, p in plays.items()
        if not p.auto
        and any(
            k in plays and plays[k].turn == p.turn and plays[k].seen("gain")
            for k in p.funds
        )
    }
    used = bool(paid & funded)
    theme = (
        bool(loops(b)["paid_any_redrawn"])
        if h == "Ironclad"
        else bool(renewals(seq, graph)["paid118"])
    )
    return (b["act"], b["room"], bool(b["cleared"]), used, theme)


def summarize(rows):
    out = Counter()
    for key, col in (("energy", 3), ("theme", 4)):
        for tag, section in (("all", rows), ("second", [r for r in rows if r[0] == 2])):
            name = f"{tag}_{key}_"
            out[name + "entered"] = int(bool(section))
            out[name + "two_fights"] = int(len(section) >= 2)
            out[name + "paid"] = int(any(r[col] for r in section))
            out[name + "paid_and_won"] = int(any(r[col] and r[2] for r in section))
            out[name + "twice"] = int(
                any(l[col] and r[col] for l, r in pairwise(section))
            )
            out[name + "two_wins"] = int(
                any(l[col] and r[col] and l[2] and r[2] for l, r in pairwise(section))
            )
    for act, room, clear, used, theme in rows:
        if act == 2:
            out["second_" + room + "_count"] += 1
            out["second_" + room + "_clear"] += int(clear)
            out["second_" + room + "_paid"] += int(theme)
            out["second_" + room + "_energy"] += int(used)
            out["second_" + room + "_conversion"] += int(clear and theme)
    return out


def measure(job):
    k, h, s, *_ = job
    result = base.measure(job)
    data = json.loads(zlib.decompress(play.path(k, h, s).read_bytes()))
    battles = data["bosses"]
    rows = [evidence(battles[str(i)], h) for i in range(len(battles))]
    result[2].update(summarize(rows))
    expected = result[2]["recycled" if h == "Ironclad" else "renewed_runs"]
    if expected != result[2]["all_theme_paid"]:
        raise ValueError("mechanism mismatch")
    return result


def install_scope():
    patch.object(base, "play", play).start()
    patch.multiple(base.prev, play=play, origin=origin, measure=measure).start()
    base.prev.scope().start()


if __name__ in ("__main__", "__mp_main__"):
    install_scope()
    if __name__ == "__main__":
        for k in sys.argv[2:]:
            if k == "report":
                Path("results/graph131-events.json").write_text(
                    encode(base.prev.report()) + "\n"
                )
            else:
                base.prev.instrument.one(k, int(sys.argv[1]))
