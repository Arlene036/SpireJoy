"""Collect paired horizons and full legal draft returns from the same public state."""

import json
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode
from g53_play import settings
from g53_screen import execute
from g54_probe import BIN
from g54_roll import BASE, START, TRAIN, lock, read, record
from joyrm.settled30 import evaluate
from v8_collect import digest

BANK = BASE / "bank"


def tasks():
    late = [
        (2, h, s, ix, vs[(s % 4)][0], vs[(s % 4)][1], vs[(s % 4)][2])
        for h, s, ix, vs in read()
        if s < START + TRAIN and ix is not None
    ]
    return late + [
        (1, h, START + i, 0, 0, 50 * (i % 2), None) for i in range(192) for h in HEROES
    ]


def source():
    return {
        "base": lock(),
        "seconds": digest(BASE / "seconds.json"),
        "program": digest(BIN),
        "probe": digest(Path("g54_probe.py")),
        "code": digest(Path(__file__)),
    }


def name(t):
    return BANK / f"{t[0]}-{t[1]}-{t[2]}.json"


def collect(t):
    act, h, s, idx, r, w, expected = t
    dst = name(t)
    if dst.exists():
        info = json.loads(dst.read_text())
        if info["task"] != list(t) or (
            not info["capped"] and info["trace"] != digest(dst.with_suffix(".z"))
        ):
            raise ValueError("task mismatch")
        return info["counts"]
    with TemporaryDirectory(dir=BANK) as tmp:
        p = Path(tmp) / "rows"
        c, e = settings("team", h, s, False)
        c[0] = BIN
        c[5:7] = ["sweep", p]
        e.update(
            SPIRE_SCHEDULE54=encode([[idx, r, w]]),
            SPIRE_FROM54=str(act),
            SPIRE_REPS53="2",
        )
        if s % 61 == 1:
            e["SPIRE_CHECK51"] = "1"
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        if expected and record(g) != expected:
            raise ValueError(("changed root", t, record(g)))
        capped = any("cap" in x for x in [g, *arms])
        if any(
            x["retry"] or x["practice"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        ):
            raise ValueError("invalid trajectory")
        draft = None
        counts = Counter(games=1, discarded=int(capped))
        info = {"task": list(t), "capped": capped, "counts": counts}
        if not capped:
            if arms:
                j, stage, _, _, m = arms[0]["fork"]
                if (
                    j < idx
                    or stage < act
                    or [a["fork"] for a in arms]
                    != [[j, stage, q, i, m] for q in range(2) for i in range(m)]
                ):
                    raise ValueError("unpaired")
                choice = next(x[3] for x in g["picks"] if x[4] == j)
                if any(
                    g[k] != arms[choice][k] for k in ("deck", "floor", "bosses", "won")
                ):
                    raise ValueError("changed factual")
                v = [evaluate(x, full=True) for x in arms]
                draft = [
                    j,
                    next(x[4] for x in g["kg"] if x[0] == j),
                    [[x["won"], x["joy"]] for x in v],
                ]
                counts.update(menus=1, options=m, wins=sum(x["won"] for x in v))
            elif any(i >= idx and len(opts) > 1 for _, _, opts, _, i in g["picks"]):
                raise ValueError("missed legal choices")
            alt = {i: v for i, y, v in g["other54"] if y == w}
            probes = []
            for b in g["probes51"]:
                if b[4] >= act:
                    u = alt.pop(b[0])
                    probes.append([b, u])
                    counts.update(combat=1, combat_options=len(u[0]))
            if alt:
                raise ValueError("extra row")
            z = dst.with_suffix(".z")
            z.write_bytes(zlib.compress(p.read_bytes(), 1))
            info.update(trace=digest(z), probes=probes, draft=draft)
    dst.write_text(encode(info))
    return counts


def main(n):
    BANK.mkdir(parents=True, exist_ok=True)
    src = source()
    marker = BANK / "source.json"
    if marker.exists() and json.loads(marker.read_text()) != src:
        raise ValueError("changed source")
    marker.write_text(encode(src))
    todo = tasks()
    counters = Counter()
    with ProcessPoolExecutor(n) as pool:
        for i, c in enumerate(pool.map(collect, todo), 1):
            counters.update(c)
            if not i % 64 or i == len(todo):
                print(i, counters, flush=True)
    if source() != src:
        raise ValueError("changed")
    (BANK / "manifest.json").write_text(
        encode(
            {"counts": counters, "data": {name(t).name: digest(name(t)) for t in todo}}
        )
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
