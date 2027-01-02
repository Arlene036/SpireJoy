"""Post-fit replay of one previously reported, disputed discard. No training labels."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

import g139_timing as old
import g145_play as play
from g26_eval import encode
from g56_policy import offset
from g129_startup import observe, softmax
from g144_case import STREAM, locate, state_id
from v8_collect import digest

META = Path("results/graph139-timing.json")
ANCHOR = Path("results/graph139-discard.json")

FRESH = range(145970000, 145970016)


def replay(key, prefix, stream):
    with patch.object(old, "play", play):
        g, rows = old.launch(key, prefix, stream)
    if (
        g["trace54"][: len(prefix)] != prefix
        or g["restart62"] != len(prefix)
        or g["practice"]
        or g["retry"]
        or "cap" in g
    ):
        raise ValueError("invalid restart")
    return g, rows


def compare(key, f, cut, opts, events, sig, streams=FRESH):
    g, rows = replay(key, cut, STREAM)
    row = next(x for x in rows if x["index"] == len(cut))
    if state_id(row) != sig:
        raise ValueError("new policy saw different tokens")
    probe = next(x for x in g["probes51"] if x[0] == len(cut))
    table = probe[5]
    z = np.asarray(row["logits"], dtype=float)
    search = offset(table) / 0.30
    raw = z - search * play.multiplier(key)[1]
    arms = []
    for a, option in enumerate(opts):
        values = []
        for s in streams:
            trial, _ = replay(key, [*cut, [2, a, len(opts)]], s)
            b = trial["bosses"][f]
            i = len(events)
            e = b["events"][i][1][3]
            if (
                b["events"][:i] != events
                or e[0] != "discard"
                or (e[2], e[1] in b["observed"][i][1]) != option
            ):
                raise ValueError("failed intervention")
            grade = observe(b)
            values.append(
                [grade["cleared"], grade["battle_score"], grade["marked_auto"]]
            )
        arms.append({"option": option, "means": np.mean(values, axis=0).tolist()})
    return {
        "evidence": probe[6],
        "raw": softmax(raw).tolist(),
        "searched": softmax(z).tolist(),
        "offset": search.tolist(),
        "arms": arms,
    }


def main():
    job = locate()
    out = {}
    for k in play.NAMES:
        out[k] = compare(k, *job)
        print(k, out[k], flush=True)
    for a, (raw, _) in play.DESIGN.items():
        b = "joint" if raw else "parent"
        if out[a]["evidence"] != out[b]["evidence"]:
            raise ValueError("different probes on same stream")
        if not np.allclose(out[a]["raw"], out[b]["raw"], atol=1e-5, rtol=0):
            raise ValueError("changed net")
    doc = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                META,
                ANCHOR,
                "g145_case.py",
                "g144_case.py",
                "g145_play.py",
                "g139_timing.py",
                "g129_startup.py",
                "g56_policy.py",
            )
        },
        "actors": {k: play.stamp(k) for k in play.NAMES},
        "state_id": job[-1],
        "streams": list(FRESH),
        "columns": ["cleared", "battle_score", "marked_auto"],
        "groups": out,
    }
    Path("results/graph145-case.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
