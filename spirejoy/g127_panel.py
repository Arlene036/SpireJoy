"""Independent menus reached by the same parent from floor one, sampled before training."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import g123_bank as bank
import g126_play as old
from g53_screen import execute
from g55_bank import offset
from g126_collect import entries
from g127_bank import BASE as RUN
from g127_bank import TEST
from joyrm.post127 import evaluate
from v8_collect import digest

BASE = RUN / "panel"
LIMIT = 64
FIELDS = (
    "next",
    "three",
    "long",
    "next_joint",
    "three_joint",
    "long_joint",
    "won",
    "pass",
)


def source(part):
    if part not in ("act1", "act2"):
        raise ValueError("unknown act")
    return {
        "parent": old.stamp("parent"),
        "records": digest(old.file("parent")),
        "files": {
            k: digest(Path(k))
            for k in (
                "g127_panel.py",
                "g123_bank.py",
                "g119_bank.py",
                "joyrm/post127.py",
                "g127_play.py",
                "g126_play.py",
            )
        },
    }


def load(part):
    if set(old.TEST) & (
        set(TEST) | set(old.prev.TEST) | {r["opening"] for r in entries("train")}
    ):
        raise ValueError("overlap")
    act = int(part[-1])
    out = []
    for h, rows in old.read("parent").items():
        # Separate opening pools for first and second act.
        candidates = [
            r
            for r in rows
            if r["opening"] in (old.TEST[:150] if act == 1 else old.TEST[150:])
            and not r["cap"]
            and any(a == act and len(opts) > 1 for a, _, opts, *_ in r["picks"])
        ]
        if len(candidates) < LIMIT:
            raise ValueError("too few openings")
        out.extend(
            {"hero": h, "opening": r["opening"], "picks": r["picks"]}
            for r in candidates[:LIMIT]
        )
    return out


def outcome(x, idx, j, sig, active):
    return evaluate(x["bosses"], idx, x["won"], sig[0])


def collect(job):
    part, t = job
    act = int(part[-1])
    dst = BASE / part / f"{t['hero']}-{t['opening']}-10.npz"
    if dst.exists():
        return [digest(dst)]
    c, e = old.settings("parent", t["hero"], t["opening"], False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if g["picks"] != t["picks"] or g["practice"] or g["retry"] or g["restart62"]:
        raise ValueError("different run")
    menus = []
    for a, _, opts, _, j in g["picks"]:
        idx = offset(g, j, False)
        if a == act and len(opts) > 1 and g["bosses"].get(str(idx), {}).get("act") == a:
            menus.append((j, idx))
    if not menus:
        return ["none"]
    j, idx = menus[t["opening"] % len(menus)]
    with patch.multiple(bank, FIELDS=FIELDS, outcome=outcome):
        return [bank.sweep(c, e, g, 10, j, idx, dst)]


def scope():
    return patch.multiple(
        bank, BASE=BASE, source=source, load=load, collect=collect, FIELDS=FIELDS
    )


def rows(part):
    with scope():
        yield from bank.rows(part)


if __name__ == "__main__":
    with scope():
        for part in ("act2", "act1"):
            bank.main(part, int(sys.argv[1]))
