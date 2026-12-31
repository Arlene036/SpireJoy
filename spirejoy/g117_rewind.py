"""Training diagnostics only. Can rewinding upstream produce different boss outcomes?"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g112_bank import load, start_key
from g117_encounters import BASE, STREAM, path, records, run, stamp
from v8_collect import digest

REPS = 16
DEPTHS = (0, 1, 3)
OUTPUT = Path("results/graph117-rewind.json")


def selections(g, start):
    stop = min(
        (j for j, a, _, _, room in g["gates54"] if a == 2 and room == "boss"),
        default=g["end"],
    )
    return [
        offers[chosen]
        for act, _, offers, chosen, j in g["picks"]
        if act == 2 and start <= j < stop
    ]


def checkpoints():
    bank = {
        (h, r["opening"]): r for h, entries in load("train").items() for r in entries
    }
    for row in records("train"):
        if row["room"] != "boss":
            continue
        if not row["lost"] or row["number"] <= max(DEPTHS):
            raise ValueError("wrong selected failure")
        r = bank[row["hero"], row["opening"]]
        g = run(r, STREAM)
        steps = g["trace54"]
        points = {}
        for j, a, _, i, room in g["gates54"]:
            if (
                a == 2
                and i is not None
                and room
                and j < len(steps)
                and steps[j][0] in (1, 2)
            ):
                points.setdefault(i, j)
        idx = row["first"]
        b = g["bosses"][str(idx)]
        if (
            points[idx] != len(row["cut"])
            or steps[: points[idx]] != row["cut"]
            or b["cleared"]
            or start_key(b) != row["key"]
        ):
            raise ValueError("original failure changed")
        for d in DEPTHS:
            t = idx - d
            yield (
                d,
                dict(
                    row,
                    first=t,
                    original_choices=selections(g, points[t]),
                    cut=steps[: points[t]],
                    key=start_key(g["bosses"][str(t)]),
                ),
            )


def replay(task):
    d, s, rep = task
    g = run(s, 117820000 + rep)
    bosses = [b for b in g["bosses"].values() if b["act"] == 2 and b["room"] == "boss"]
    if "cap" in g or len(bosses) > 1 or (not d and len(bosses) != 1):
        raise ValueError("unmatched or incomplete run")
    picks = selections(g, len(s["cut"]))
    if not d and picks:
        raise ValueError("post-boss selection")
    return {
        "depth": d,
        "hero": s["hero"],
        "opening": s["opening"],
        "trial": rep,
        "reached": int(bool(bosses)),
        "clear": int(bool(bosses) and bosses[0]["cleared"]),
        "new_pick": int(bool(picks)),
        "changed_win": int(
            bool(bosses) and bosses[0]["cleared"] and picks != s["original_choices"]
        ),
    }


def summary(rows):
    cells = {}
    for v in rows:
        key = (v["hero"], v["opening"])
        slot = cells.setdefault(key, {d: {} for d in DEPTHS})[v["depth"]]
        if v["trial"] in slot or v["clear"] > v["reached"]:
            raise ValueError("invalid attempt")
        slot[v["trial"]] = v
    if any(
        set(slot) != set(range(REPS)) for a in cells.values() for slot in a.values()
    ):
        raise ValueError("partial sequence")
    out = {}
    for h in HEROES:
        hero = [group for (name, _), group in cells.items() if name == h]
        data = {}
        for d in DEPTHS:
            order = [r for group in hero for r in group[d].values()]
            available = [sum(x["clear"] for x in group[d].values()) for group in hero]
            data[str(d)] = {
                "states": len(hero),
                "trials": len(order),
                "any": sum(x > 0 for x in available),
                "mixed": sum(0 < x < REPS for x in available),
                "new": sum(
                    x > 0 and not any(t["clear"] for t in g[0].values())
                    for x, g in zip(available, hero, strict=True)
                ),
                **{
                    k: sum(r[k] for r in order)
                    for k in ("reached", "clear", "new_pick", "changed_win")
                },
            }
        out[h] = data
    return out


def report(n=0):
    f = BASE / "rewind.json"
    meta = {
        "script": digest(Path(__file__)),
        "actor": stamp("control"),
        "bank": digest(path("train")),
        "reps": REPS,
    }
    if n and not f.exists():
        tasks = [(d, s, i) for d, s in checkpoints() for i in range(REPS)]
        with ThreadPoolExecutor(n) as pool:
            rows = []
            for r in pool.map(replay, tasks):
                rows.append(r)
                if len(rows) % 192 == 0:
                    print(len(rows), flush=True)
            f.write_text(encode([meta, rows]))
    actual, rows = json.loads(f.read_text())
    if actual != meta or len(rows) != REPS * len(DEPTHS) * sum(
        t["room"] == "boss" for t in records("train")
    ):
        raise ValueError("incompatible bank")
    return {"source": meta, "data": digest(f), "heroes": summary(rows)}


if __name__ == "__main__":
    result = report(int(sys.argv[1]))
    OUTPUT.write_text(encode(result) + "\n")
    print(result["heroes"])
