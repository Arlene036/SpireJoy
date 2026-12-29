"""Hold the prefix fixed, resample a lost Act 1 encounter. All data are simulator runs."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g78_play import settings, stamp
from v8_collect import digest

BASE = Path("runs/g79")
DEV = range(198000000, 198000100)


def play(h, s, prefix=None, u=41, cold=False):
    cmd, env = settings("cold" if cold else "full", h, s, False)
    p = prefix or []
    env.update(SPIRE_TRAIL54="1", SPIRE_STREAM=str(u), SPIRE_PREFIX62=encode(p))
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["retry"]
        or g["practice"]
        or g["restart62"] != len(p)
        or g["trace54"][: len(p)] != p
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("bad history")
    return g


def loss(g):
    for j, act, fl, b, k in g["gates54"]:
        if act == 1 and b is not None and not g["bosses"][str(b)]["cleared"]:
            return [j, fl, str(b), k]
    return None


def trial(pair):
    h, s = pair
    g = play(h, s)
    r = loss(g)
    if r is None:
        return [h, s, None]
    j, fl, b, k = r
    p = g["trace54"][:j]
    game = g["bosses"][b]
    results = []
    for cold in (False, True):
        wins = 0
        for u in range(4):
            t = play(h, s, p, 8200000 + u, cold)
            a = t["bosses"][b]
            if (
                t["gates54"][: int(b) * 2 + 1] != g["gates54"][: int(b) * 2 + 1]
                or any(a[v] != game[v] for v in ("room", "boss", "original", "act"))
                or any(
                    t["bosses"][str(i)] != g["bosses"][str(i)] for i in range(int(b))
                )
            ):
                raise ValueError("changed start")
            wins += int(a["cleared"])
        results.append(wins)
    return [h, s, [k, fl, game["boss"], *results]]


def main(n):
    BASE.mkdir(exist_ok=True)
    lock = {
        "code": digest(Path(__file__)),
        "parent": stamp("full"),
        "cold": stamp("cold"),
    }
    path = BASE / "probe.jsonl"
    if not path.exists():
        path.write_text(encode(lock) + "\n")
    with path.open() as f:
        if json.loads(next(f)) != lock:
            raise ValueError("stale probe")
        rows = list(map(json.loads, f))
    jobs = [(h, s) for s in DEV for h in HEROES]
    with ThreadPoolExecutor(n) as pool, path.open("a") as out:
        for row in pool.map(trial, jobs[len(rows) :]):
            rows.append(row)
            print(encode(row), file=out, flush=True)
    if [(h, s) for h, s, _ in rows] != jobs:
        raise ValueError("missing starts")
    results = {}
    for h in HEROES:
        games = [r for hero, _, r in rows if hero == h and r]
        results[h] = {}
        for key in ("all", "boss", "elite", "monster"):
            cohort = [r for r in games if key == "all" or r[0] == key]
            results[h][key] = {
                "n": len(cohort),
                "rescued": sum(bool(r[3] + r[4]) for r in cohort),
                "normal": sum(r[3] for r in cohort),
                "cold": sum(r[4] for r in cohort),
                "lost_all": Counter(r[2] for r in cohort if r[3] + r[4] == 0),
            }
        print(h, results[h]["all"])
    Path("results/graph79-probe.json").write_text(
        encode({"source": lock, "evidence": digest(path), "summary": results}) + "\n"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
