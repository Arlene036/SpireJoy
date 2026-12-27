"""Training-data audit only. Test whether more suffixes can diversify the W signal."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g62_front import original, roots
from g62_widen import data as old
from g63_front import data
from g68_play import ARMS, BASE, TEST, configured, folder, stamp
from v8_collect import digest

TRIALS = 12
ARCHIVE = BASE / "attempts.jsonl"


def starts():
    a, b = old()
    c, d, e = data()
    sources = original() + a + c + d
    seen = {(x["hero"], x["opening"]) for x in [*sources, *b, *e] if x["won"]}
    for h, s, seq in roots(sources):
        if s in TEST:
            raise ValueError("invalid training source")
        yield h, s, seq, (h, s) in seen


def attempt(job):
    index, h, s, cut, rep = job
    mode = "fight" if rep % 2 else "unit"
    stream = 680000 + rep
    cmd, env = configured(folder(ARMS["base"]), h, s, stream, "robust", mode)
    env.update(SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(cut))
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["trace54"][: len(cut)] != cut
        or g["restart62"] != len(cut)
        or g["practice"]
        or g["retry"]
        or g["end"] != len(g["trace54"])
        or ("cap" in g and (g["cap"][0] != "turns" or g["won"]))
    ):
        raise ValueError("bad replay")
    if (
        g["won"]
        and sum(
            b["act"] == 3 and b["room"] == "boss" and b["cleared"]
            for b in g["bosses"].values()
        )
        != 2
    ):
        raise ValueError("missing boss")
    return {
        "id": index,
        "opening": s,
        "hero": h,
        "mode": mode,
        "stream": stream,
        "start": len(cut),
        "won": int(g["won"]),
        "cap": int("cap" in g),
        "actions": g["trace54"] if g["won"] else [],
    }


def main(n):
    cases = list(starts())
    meta = {
        "source": digest(Path(__file__)),
        "actor": stamp("base"),
        "repeats": TRIALS,
        "prefixes": sha256(encode(cases).encode()).hexdigest(),
    }
    tasks = [
        (i, h, s, seq, r)
        for i, (h, s, seq, _) in enumerate(cases)
        for r in range(TRIALS)
    ]
    if not ARCHIVE.exists():
        temp = ARCHIVE.with_suffix(".tmp")
        with ThreadPoolExecutor(n) as pool, temp.open("w") as f:
            print(encode(meta), file=f)
            for i, x in enumerate(pool.map(attempt, tasks), 1):
                print(encode(x), file=f)
                if i % 200 == 0:
                    f.flush()
                    print(i, len(tasks), flush=True)
        temp.replace(ARCHIVE)
    groups = defaultdict(Counter)
    sources = defaultdict(set)
    success = defaultdict(set)
    previous = defaultdict(set)
    with ARCHIVE.open() as f:
        if json.loads(next(f)) != meta:
            raise ValueError("changed sources")
        for (i, h, s, cut, r), x in zip(tasks, map(json.loads, f), strict=True):
            if (
                (i, h, s, len(cut), 680000 + r)
                != (x["id"], x["hero"], x["opening"], x["start"], x["stream"])
                or x["won"]
                and x["actions"][: len(cut)] != cut
            ):
                raise ValueError("wrong continuation")
            sources[h].add(s)
            if x["won"]:
                success[h].add(s)
            if cases[i][-1]:
                previous[h].add(s)
            groups[h].update(
                trials=1, clears=x["won"], caps=x["cap"], roots=int(r == 0)
            )
            groups[h][x["mode"] + "_clears"] += x["won"]
    report = {"manifest": meta, "archive": digest(ARCHIVE), "heroes": {}}
    for h in HEROES:
        report["heroes"][h] = {
            **groups[h],
            "unique": len(sources[h]),
            "cleared_seeds": len(success[h]),
            "previous": len(previous[h]),
            "new": len(success[h] - previous[h]),
        }
    print(report["heroes"])
    Path("results/graph68-frontier.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
