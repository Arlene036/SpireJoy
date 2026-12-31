"""Training and held banks get disjoint independent recovery attempts on deep paths."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g110_bank import DIR, TRIALS, cut_at, index, load, rank, sample
from v8_collect import digest

MORE = 160


def improve(row):
    s, h = row["opening"], row["hero"]
    rng = Random(110987 + s)
    pool = [row["best"]]
    history = []
    for i in range(MORE):
        if pool[0]["won"]:
            break
        r = pool[0] if i % 3 else rng.choice(pool)
        t = cut_at(r, i + 1, rng)
        if i % 3 == 1:
            battle = max(
                j for j, _, _, idx, room in r["gates"] if idx is not None and room
            )
            t = rng.randrange(battle, len(r["actions"]))
        v = sample(h, s, i + TRIALS, r["actions"][:t])
        history.append([v[k] for k in ("cut", "floor", "acts", "won", "cap", "joy")])
        if not v["cap"] and all(v["actions"] != b["actions"] for b in pool):
            pool.append(v)
            pool.sort(key=rank, reverse=True)
            del pool[5:]
    return {"opening": s, "hero": h, "best": pool[0], "attempts": history}


def file(valid):
    return DIR / ("deep_hold.json" if valid else "deep_train.json")


def top(rows, valid):
    return [
        r
        for h in HEROES
        for r in sorted(
            [x for x in rows if x["hero"] == h],
            key=lambda a: rank(a["best"]),
            reverse=True,
        )[: 2 if valid else 4]
    ]


def read(valid):
    data = json.loads(file(valid).read_text())
    rows = load(valid)
    if data["source"] != digest(Path(__file__)) or data["base"] != digest(index(valid)):
        raise ValueError("changed continuation")
    for x, r in zip(top(rows, valid), data["extra"], strict=True):
        if (
            x["opening"] != r["opening"]
            or x["hero"] != r["hero"]
            or rank(x["best"]) > rank(r["best"])
        ):
            raise ValueError("mismatched trajectory")
        x.update(best=r["best"], attempts=r["attempts"])
    return rows


def main(valid, n):
    if not file(valid).exists():
        with ThreadPoolExecutor(n) as pool:
            extra = list(pool.map(improve, top(load(valid), valid)))
        file(valid).write_text(
            encode(
                {
                    "base": digest(index(valid)),
                    "extra": extra,
                    "source": digest(Path(__file__)),
                }
            )
        )
    for r in read(valid):
        if "attempts" in r:
            print(valid, r["hero"], len(r["attempts"]), rank(r["best"]), flush=True)


if __name__ == "__main__":
    if sys.argv[1] not in ("train", "hold"):
        raise ValueError("split")
    main(sys.argv[1] == "hold", int(sys.argv[2]))
