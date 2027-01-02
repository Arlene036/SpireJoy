"""Revisit one naturally observed activation under fresh action streams. Never train on this case."""

import json
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import g139_play as play
from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g129_startup import CARD, observe
from v8_collect import digest
from v9_data import decode

OPENING = 335700198
HERO = "Silent"
STREAMS = range(139950000, 139950032)
KEYS = ("guard", "context", "joint")


def launch(key, cut=None, stream=41):
    cmd, env = play.settings(key, HERO, OPENING, False)
    env["SPIRE_TRAIL54"] = "1"
    if cut is not None:
        env.update(
            SPIRE_PREFIX62=encode(cut),
            SPIRE_STREAM=str(stream),
            SPIRE_SAMPLE122=str(stream * 1000000007 + OPENING),
        )
    with TemporaryDirectory() as tmp:
        dst = Path(tmp) / "state"
        cmd[5:7] = ["trace-cal", dst]
        g = json.loads(execute(cmd, env).stdout)
        return g, list(decode(dst))


def decision(r, i):
    j = r["cls_tok"][i]
    return name(vocab()[int(r["cat"][j, 17])][1]), bool(r["cont"][j, 9])


def run(job):
    key, stream, cut, k, prefix_events = job
    g, rows = launch(key, cut, stream)
    b = g["bosses"][k]
    if (
        g["trace54"][: len(cut)] != cut
        or g["restart62"] != len(cut)
        or g["practice"]
        or g["retry"]
        or b["events"][: len(prefix_events)] != prefix_events
        or not observe(b)["installed"]
    ):
        raise ValueError("wrong suffix")
    mapping = {i: t for i, h, t, *_ in g["probes51"] if h == int(k) and i >= len(cut)}
    options = [r for r in rows if r["index"] in mapping and r["dtype"] == 2]
    events = [(i, t, e) for i, (t, _, _, e) in b["events"] if e[0] == "discard"]
    grade = observe(b)
    rec = Counter(
        n=1,
        won=int(b["cleared"]),
        triggered=int(grade["marked_auto"] > 0),
        triggered_and_clear=int(grade["marked_auto"] > 0 and b["cleared"]),
        score=grade["battle_score"],
        any_discard=int(bool(events)),
    )
    # If a forced discard or another prompt prevents a one-to-one match,
    # keep the battle outcome but make no claim about the legal menus.
    for r, (i, t, e) in zip(options, events):
        if (
            mapping[r["index"]] != t
            or not (r["cls_kind"] == 6).all()
            or decision(r, r["a"]) != (e[2], e[1] in b["observed"][i][1])
        ):
            return rec
    if len(options) != len(events):
        return rec
    opportunities = [
        r for r in options if any(r["cont"][idx, 9] for idx in r["cls_tok"])
    ]
    chosen = sum(decision(r, r["a"])[1] for r in opportunities)
    rec.update(
        aligned=1,
        menus=len(options),
        sly_menus=len(opportunities),
        any_sly=int(bool(opportunities)),
        sly_picks=chosen,
        any_pick=int(chosen > 0),
    )
    return rec


def main():
    g, rows = launch("joint")
    p = play.path("joint", HERO, OPENING)
    if json.loads(zlib.decompress(p.read_bytes()))["bosses"] != g["bosses"]:
        raise ValueError("wrong base game")
    (k,) = [k for k, b in g["bosses"].items() if observe(b)["installed"]]
    indexes = {j for j, i, *_ in g["probes51"] if i == int(k)}
    (j,) = [
        r["index"]
        for r in rows
        if r["index"] in indexes
        and r["dtype"] == 1
        and r["cls_kind"][r["a"]] in (1, 2)
        and decision(r, r["a"])[0] == CARD
    ]
    prefix = g["trace54"][: j + 1]
    events = g["bosses"][k]["events"]
    card = next(e[1] for _, (_, _, _, e) in events if e[0] == "play" and e[2] == CARD)
    until = next(i for i, (_, _, _, e) in events if e[:2] == ["finish", card])
    prefix_events = events[: until + 1]
    counts = {}
    with ProcessPoolExecutor(2) as pool:
        for key in KEYS:
            items = list(
                pool.map(
                    run, [(key, stream, prefix, k, prefix_events) for stream in STREAMS]
                )
            )
            c = Counter()
            for row in items:
                c.update(row)
            counts[key] = c
            print(key, c, flush=True)
    out = {
        "opening": OPENING,
        "fight": int(k),
        "through": j,
        "streams": list(STREAMS),
        "counts": counts,
        "actors": {key: play.stamp(key) for key in KEYS},
        "source": {
            str(x): digest(Path(x))
            for x in (
                p,
                "g139_timing.py",
                "g139_play.py",
                "v9_data.py",
                "g129_startup.py",
                play.BIN,
            )
        },
    }
    Path("results/graph139-timing.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
