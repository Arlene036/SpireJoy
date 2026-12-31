"""Exploratory diagnosis. Hold the prefix, vary one menu, or take over at boss entry."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g110_hold import points
from g111_bank import BASE, DIR, load
from g111_hold import ACTORS
from g111_play import settings, stamp
from v8_collect import digest

OUT = Path("results/graph111-handoff.json")
REPS = 8


def starts():
    for idx, x in enumerate(r for r in load() if r["best"]["won"]):
        b = x["best"]
        j = next(len(c) for t, c, *_ in points(b) if t == "draft")
        first, last = [v[0] for v in b["gates"] if v[1] == 3 and v[4] == "boss"]
        kind, witness, n = b["actions"][j]
        if kind != 10 or not j < first < last or n < 2:
            raise ValueError("invalid endgame")
        for a in range(n + 2):
            cut = (
                b["actions"][:j] + [[kind, a, n]]
                if a < n
                else b["actions"][: first if a == n else last]
            )
            for i in range(REPS):
                yield idx, x["hero"], x["opening"], j, n, witness, a, 111600000 + i, cut


@lru_cache(maxsize=8)
def probe(h, s, j, prefix):
    # The sampler logs picks only in the policy-controlled suffix. Recover the
    # menu separately, one action before the intervention.
    c, e = settings("parent", h, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_PREFIX62=prefix)
    g = json.loads(execute(c, e).stdout)
    (p,) = [x for x in g["picks"] if x[-1] == j]
    if g["trace54"][:j] != json.loads(prefix) or g["trace54"][j] != [
        10,
        p[3],
        len(p[2]),
    ]:
        raise ValueError("wrong action encoding")
    return p[2]


def trial(job):
    k, idx, h, s, j, n, witness, a, stream, cut = job
    c, e = settings(k, h, s, False)
    e.update(SPIRE_STREAM=str(stream), SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(cut))
    g = json.loads(execute(c, e).stdout)
    menu = probe(h, s, j, encode(cut[:j]))
    if (
        g["trace54"][: len(cut)] != cut
        or g["restart62"] != len(cut)
        or g["practice"]
        or g["retry"]
        or len(g["trace54"]) != g["end"]
        or g["trace54"][j] != [10, a if a < n else witness, n]
        or len(menu) != n
    ):
        raise ValueError("incorrect intervention")
    fights = [b for b in g["bosses"].values() if b["room"] == "boss" and b["act"] == 3]
    count = sum(b["cleared"] for b in fights)
    if g["won"] != (count == 2):
        raise ValueError("unknown boss outcome")
    return [
        idx,
        h,
        s,
        j,
        n,
        witness,
        a,
        stream,
        menu,
        int(bool(fights)),
        int(count > 0),
        int(g["won"]),
        int("cap" in g),
    ]


def report(workers=None, actors=ACTORS):
    jobs = list(starts())
    result = {}
    words = vocab()
    for k in actors:
        sig = {
            "bank": digest(DIR / "index.json"),
            "actor": stamp(k),
            "source": digest(Path(__file__)),
        }
        path = BASE / f"handoff-{k}.json"
        if workers and not path.exists():
            with ThreadPoolExecutor(workers) as pool:
                paths = list(pool.map(trial, [(k, *a) for a in jobs]))
            path.write_text(encode([sig, paths]))
        source, paths = json.loads(path.read_text())
        if source != sig:
            raise ValueError("signature mismatch")
        data = {}
        for z, job in zip(paths, jobs, strict=True):
            if z[:8] != list(job[:-1]):
                raise ValueError("unpaired replay")
            idx, h, _, _, n, prior, a, _, choices, reached, first, win, cap = z
            names = [name(words[t][1]) if kind == 17 else "skip" for kind, t in choices]
            if any(c[0] not in (17, 18) for c in choices):
                raise ValueError("unknown action")
            record = data.setdefault(
                str(idx),
                {"hero": h, "options": names, "original_index": prior, "slots": {}},
            )
            if names != record["options"]:
                raise ValueError("menu changed")
            counts = record["slots"].setdefault(
                str(a) if a < n else ("first" if a == n else "last"), Counter()
            )
            counts.update(trials=1, entered=reached, passed=first, won=win, capped=cap)
        result[k] = {"source": sig, "archive": digest(path), "games": data}
        if workers:
            print(k, len(paths), flush=True)
    return result


if __name__ == "__main__":
    data = report(int(sys.argv[1]), sys.argv[2:] or ACTORS)
    if not sys.argv[2:]:
        OUT.write_text(encode(data) + "\n")
