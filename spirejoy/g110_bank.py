"""Training-only search over legal self-play prefixes of the frozen parent."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g53_screen import execute
from g109_play import settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest

BASE = Path("runs/g110")
DIR = BASE / "bank"
TEST = [b + i for b in (268100000, 268300000, 268500000, 268700000) for i in range(250)]
N = 24
VALID = 12
WIDTH = 6
TRIALS = 96


def jobs(valid):
    start, n = (267300000, VALID) if valid else (267100000, N)
    return [(h, start + 2 * i + k) for i in range(n) for k, h in enumerate(HEROES)]


def sample(h, s, i, cut):
    c, e = settings("stock", h, s, False)
    seed = (s - 267000000) * 4096 + i
    t = (0.30, 0.60, 0.40, 0.8)[i % 4]
    e.update(
        SPIRE_STREAM=str(seed),
        SPIRE_TRAIL54="1",
        SPIRE_PREFIX62=encode(cut),
        SPIRE_FAMILIES60=f"{t},1,1",
    )
    if i % 8 in (3, 6):
        e["SPIRE_CARD_TEMP69"] = "0.85"
    g = json.loads(execute(c, e).stdout)
    if (
        g["restart62"] != len(cut)
        or g["trace54"][: len(cut)] != cut
        or g["end"] != len(g["trace54"])
        or g["practice"]
        or g["retry"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("invalid prefix or run")
    fights = list(g["bosses"].values())
    return {
        "actions": g["trace54"],
        "gates": g["gates54"],
        "won": int(g["won"]),
        "floor": g["floor"],
        "acts": sum(int(b["cleared"]) for b in fights if b["room"] == "boss"),
        "cap": int("cap" in g),
        "trial": i,
        "cut": len(cut),
        "joy": evaluate(g, full=True)["joy"],
    }


def rank(r):
    return (r["won"], r["acts"], r["floor"], r["joy"])


def cut_at(r, i, rng):
    a = r["actions"]
    battles = [m for m, _, _, idx, kind in r["gates"] if idx is not None and kind]
    if i % 19 == 0 or not battles:
        return 0
    if i % 8 == 0:
        # Replay a partial combat. Never resume after the last action.
        return rng.randrange(battles[-1], len(a))
    depth = rng.choice((1, 1, 2, 2, 3, 4, 6, 8))
    p = battles[max(0, len(battles) - depth)]
    if i % 3:
        p = next(
            (t for t in reversed(range(p)) if a[t][2] > 1 and a[t][0] in (9, 10, 15)), 0
        )
    return p


def search(job):
    h, s = job
    f = DIR / f"{s}.json"
    if not f.exists():
        rng = Random(110 + s)
        pool = []
        history = []
        for i in range(TRIALS):
            cut = []
            if i:
                r = rng.choice(pool[:3] if i % 2 else pool)
                cut = r["actions"][: cut_at(r, i, rng)]
            v = sample(h, s, i, cut)
            history.append(
                [v[k] for k in ("cut", "floor", "acts", "won", "cap", "joy")]
            )
            if i == 0:
                first = v
            if not v["cap"] and all(v["actions"] != x["actions"] for x in pool):
                pool.append(v)
                pool.sort(key=rank, reverse=True)
                del pool[WIDTH:]
            if not pool:
                pool.append(v)
            if pool[0]["won"]:
                break
        best = pool[0]
        if best["cap"] or rank(best) < rank(first):
            raise ValueError("censored elite")
        data = {
            "hero": h,
            "opening": s,
            "initial": first,
            "best": best,
            "history": history,
        }
        temp = f.with_suffix(".tmp")
        temp.write_text(encode(data) + "\n")
        temp.replace(f)
    d = json.loads(f.read_text())
    if (h, s) != (d["hero"], d["opening"]) or len(d["history"]) > TRIALS:
        raise ValueError("cache mismatched")
    return d


def source():
    return {"sampler": stamp("stock"), "script": digest(Path(__file__))}


def index(valid):
    return DIR / ("hold.json" if valid else "train.json")


def load(valid=False):
    data = json.loads(index(valid).read_text())
    if data["source"] != source() or set(TEST) & {s for _, s in jobs(valid)}:
        raise ValueError("changed curriculum")
    records = []
    for (h, s), sha in zip(jobs(valid), data["rows"], strict=True):
        p = DIR / f"{s}.json"
        if digest(p) != sha:
            raise ValueError("changed trajectory")
        d = json.loads(p.read_text())
        if (d["hero"], d["opening"]) != (h, s):
            raise ValueError("wrong trajectory")
        records.append(d)
    return records


def main(workers):
    DIR.mkdir(parents=True, exist_ok=True)
    key = DIR / "source.json"
    src = source()
    if not key.exists():
        key.write_text(encode(src))
    if json.loads(key.read_text()) != src:
        raise ValueError("bank changed")
    for valid in (False, True):
        with ThreadPoolExecutor(workers) as pool:
            for i, r in enumerate(pool.map(search, jobs(valid))):
                b = r["best"]
                print(
                    valid,
                    i,
                    r["hero"],
                    len(r["history"]),
                    b["floor"],
                    b["acts"],
                    b["won"],
                    flush=True,
                )
        if source() != src:
            raise ValueError("source changed")
        index(valid).write_text(
            encode(
                {
                    "source": src,
                    "rows": [digest(DIR / f"{s}.json") for _, s in jobs(valid)],
                }
            )
        )
        load(valid)


if __name__ == "__main__":
    main(int(sys.argv[1]))
