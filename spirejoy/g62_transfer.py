"""Last-boss practice tests. Never aggregate them into the uninterrupted panel."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g53_screen import execute
from g62_expand import setup
from g62_front import original, roots
from g62_policy import BASE, REGIMES, info, path
from g62_schedule import get, schedule, stamp
from g62_widen import data
from joyrm.settled30 import evaluate
from v8_collect import digest

STREAMS = range(50000, 50004)
ARMS = ("base", *REGIMES)


def panel(plan, candidates):
    all_used = {s for batch in plan for _, s, _, _, _ in batch}
    for h, s, seq in candidates:
        seen = [
            p for batch in plan for hero, t, _, p, _ in batch if hero == h and t == s
        ]
        if any(p[: len(seq)] == seq for p in seen):
            label = "exact"
        elif s in all_used:
            label = "other_route"
        else:
            label = "other_start"
        for u in STREAMS:
            yield h, s, seq, u, label


def trial(t):
    k, (h, s, seq, u, _) = t
    c, e = setup(path(k), h, s, u, "unit", seq)
    g = json.loads(execute(c, e).stdout)
    if (
        g["restart62"] != len(seq)
        or g["retry"]
        or g["practice"]
        or ("cap" in g and (g["cap"][0] != "turns" or g["won"]))
    ):
        raise ValueError("unexpected continuation")
    bosses = sorted(
        (
            (int(i), v)
            for i, v in g["bosses"].items()
            if v["act"] == 3 and v["room"] == "boss"
        )
    )
    if (
        len(bosses) != 2
        or not bosses[0][1]["cleared"]
        or bosses[1][1]["cleared"] != g["won"]
    ):
        raise ValueError("last boss drift")
    last = bosses[1][1]
    return [
        int(g["won"]),
        last["turns"],
        evaluate(g, full=True)["joy"],
        int("cap" in g),
    ]


def build():
    p = schedule(get())
    more, _ = data()
    tasks = list(panel(p, roots(original() + more)))
    return tasks, {
        "code": digest(Path(__file__)),
        "setup": stamp(p),
        "tasks": stamp(tasks),
    }


def run(k, n):
    if k not in ARMS:
        raise ValueError(k)
    tasks, lock = build()
    with ThreadPoolExecutor(n) as pool:
        rows = list(pool.map(trial, [(k, t) for t in tasks]))
    out = {"header": lock, "actor": digest(path(k) / "scratch.pt"), "rows": rows}
    (BASE / (k + ".probe")).write_text(encode(out))
    print(k, len(rows), sum(x[0] for x in rows), flush=True)


def report():
    tasks, lock = build()
    data = {}
    for k in ARMS:
        if k != "base":
            info(k)
        m = json.loads((BASE / (k + ".probe")).read_text())
        if (
            m["header"] != lock
            or m["actor"] != digest(path(k) / "scratch.pt")
            or len(m["rows"]) != len(tasks)
        ):
            raise ValueError("changed probes")
        data[k] = m["rows"]
    cells = defaultdict(list)
    for i, (h, s, _, _, label) in enumerate(tasks):
        cells[h + "/" + label].append(i)
        cells[h + "/all"].append(i)
    report = {}
    for name, idx in sorted(cells.items()):
        m = {
            "n": len(idx),
            "roots": len(idx) // len(STREAMS),
            "openings": len({tasks[i][1] for i in idx}),
        }
        for k in ARMS:
            wins = Counter(tasks[i][1] for i in idx if data[k][i][0])
            m[k] = {
                "wins": sum(wins.values()),
                "winning_openings": len(wins),
                "most_on_one": max(wins.values(), default=0),
                "caps": sum(data[k][i][3] for i in idx),
                "mean_J": sum(data[k][i][2] for i in idx) / len(idx),
                "more_than_parent": sum(
                    data[k][i][0] > data["base"][i][0] for i in idx
                ),
                "less_than_parent": sum(
                    data[k][i][0] < data["base"][i][0] for i in idx
                ),
            }
        report[name] = m
        print(name, len(idx), [m[k]["wins"] for k in ARMS])
    out = {
        "header": lock,
        "results": report,
        "models": {k: digest(path(k) / "scratch.pt") for k in ARMS},
    }
    Path("results/graph62-transfer.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        report()
    else:
        for k in sys.argv[2:]:
            run(k, int(sys.argv[1]))
