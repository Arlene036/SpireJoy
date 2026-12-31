"""Mine successful suffixes from training games only. Never imitate the stored action."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import encode
from g53_screen import execute
from g81_reach import OUT
from g81_reach import read as original
from g109_play import settings, stamp
from g110_deep import file, read
from v8_collect import digest

BASE = Path("runs/g111")
DIR = BASE / "frontier"
TEST = [b + i for b in (270100000, 270300000, 270500000, 270700000) for i in range(250)]
LIMIT = 160


def seeds():
    return [
        x
        for x in original() + read(False)
        if x["best"]["acts"] >= 2 and x["best"]["floor"] >= 45
    ]


def simulate(h, s, stream, t, prefix):
    c, e = settings("stock", h, s, False)
    e.update(
        SPIRE_STREAM=str(stream),
        SPIRE_TRAIL54="1",
        SPIRE_PREFIX62=encode(prefix),
        SPIRE_FAMILIES60=f"{t},1,1",
    )
    g = json.loads(execute(c, e).stdout)
    a = g["trace54"]
    if (
        g["restart62"] != len(prefix)
        or a[: len(prefix)] != prefix
        or g["end"] != len(a)
        or g["practice"]
        or g["retry"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("invalid self-play prefix")
    fights = g["bosses"]
    b = fights[str(len(fights) - 1)]
    # Search tie-break only. Does not enter observations, logits or any return.
    progress = sum(
        max(0, ev[2] - max(0, ev[3]))
        for _, (*_, ev) in b["events"]
        if ev[0] == "hit" and ev[1] != "self"
    )
    return {
        "actions": a,
        "gates": g["gates54"],
        "won": int(g["won"]),
        "floor": g["floor"],
        "acts": sum(int(z["cleared"]) for z in fights.values() if z["room"] == "boss"),
        "cap": int("cap" in g),
        "damage": progress,
        "stream": stream,
        "cut": len(prefix),
    }


def rank(b):
    return (b["won"], b["acts"], b["floor"], b["damage"])


def mine(job):
    j, row = job
    s, h, r = row["opening"], row["hero"], row["best"]
    dest = DIR / f"{s}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    rng = Random(111987 + s)
    base = 111100000 + 1024 * j
    trial = simulate(h, s, base, 0.3, r["actions"][:-1])
    if r["won"] and not trial["won"]:
        raise ValueError("failed to reproduce a success")
    pool = [trial]
    log = []
    for i in range(1, LIMIT + 1):
        if pool[0]["won"]:
            break
        b = rng.choice(pool[:2] if i % 3 else pool)
        starts = [a for a, _, _, idx, k in b["gates"] if idx is not None and k]
        actions = b["actions"]
        final = starts[-1]
        if i % 4 == 0:
            at = rng.randrange(final, len(actions))
        else:
            back = rng.choice([2, 2, 3, 4, 5, 6])
            at = starts[max(0, len(starts) - back)]
            if i % 2:
                at = next(
                    (
                        t
                        for t in reversed(range(at))
                        if actions[t][0] in (9, 10, 15) and actions[t][2] > 1
                    ),
                    at,
                )
        x = simulate(
            h, s, base + i, (0.25, 0.45, 0.65, 0.30, 0.85)[i % 5], actions[:at]
        )
        log.append([at, *rank(x), x["cap"]])
        if not x["cap"] and all(x["actions"] != z["actions"] for z in pool):
            pool.append(x)
            rng.shuffle(pool)
            pool.sort(key=rank, reverse=True)
            del pool[6:]
    best = pool[0]
    result = {
        "opening": s,
        "hero": h,
        "best": best,
        "prior": r["won"],
        "initial": rank(trial),
        "log": log,
    }
    tmp = dest.with_suffix(".part")
    tmp.write_text(encode(result))
    tmp.replace(dest)
    return result


def sources():
    return {
        "stock": stamp("stock"),
        "files": {str(x): digest(x) for x in (OUT, file(False), Path(__file__))},
    }


def load():
    manifest = json.loads((DIR / "index.json").read_text())
    if manifest["source"] != sources():
        raise ValueError("source changed")
    out = []
    for x in seeds():
        s = x["opening"]
        p = DIR / f"{s}.json"
        if digest(p) != manifest["runs"][str(s)] or s in TEST:
            raise ValueError("cache changed")
        row = json.loads(p.read_text())
        if (s, x["hero"]) != (row["opening"], row["hero"]):
            raise ValueError("crossed paths")
        out.append(row)
    return out


def main(n):
    DIR.mkdir(parents=True, exist_ok=True)
    src = sources()
    f = DIR / "source.json"
    if not f.exists():
        f.write_text(encode(src))
    if json.loads(f.read_text()) != src:
        raise ValueError("stale files")
    ids = {}
    with ThreadPoolExecutor(n) as p:
        for r in p.map(mine, enumerate(seeds())):
            s = r["opening"]
            ids[str(s)] = digest(DIR / f"{s}.json")
            print(r["hero"], s, r["prior"], len(r["log"]), rank(r["best"]), flush=True)
    if sources() != src:
        raise ValueError("changed sources")
    (DIR / "index.json").write_text(encode({"source": src, "runs": ids}))
    load()


if __name__ == "__main__":
    main(int(sys.argv[1]))
