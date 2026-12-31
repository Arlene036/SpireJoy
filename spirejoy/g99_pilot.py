"""Development-only, before choosing the teacher temperature."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g98_play import settings, stamp
from g99_play import BASE, TEST
from joyrm.scratch27 import evaluate as brief
from joyrm.settled30 import evaluate
from v8_collect import digest

DEV = range(240100000, 240100100)
CONFIGS = ("1,1,1", ".30,1,1", "1,1,.20", ".30,1,.20")


def sim(task):
    k, h, s = task
    c, e = settings("fixed", h, s, False)
    e["SPIRE_FAMILIES60"] = k
    g = json.loads(execute(c, e).stdout)
    if g["practice"] or g["retry"] or g["restart62"] or "cap" in g:
        raise ValueError("censored development run")
    return [
        k,
        h,
        s,
        g["won"],
        brief(g)["acts"],
        g["end"],
        evaluate(g, full=True)["joy"],
    ]


def summarize(data):
    if set(DEV) & set(TEST) or [(k, h, s) for k, h, s, *_ in data] != [
        (k, h, s) for s in DEV for h in HEROES for k in CONFIGS
    ]:
        raise ValueError("not paired")
    stats = {}
    for h in HEROES:
        stats[h] = {}
        for k in CONFIGS:
            rows = [r for r in data if r[:2] == [k, h]]
            stats[h][k] = {
                "n": len(rows),
                "wins": sum(r[3] for r in rows),
                "act1": sum(r[4] >= 1 for r in rows),
                "act2": sum(r[4] >= 2 for r in rows),
                "joy": sum(r[6] for r in rows) / len(rows),
            }
    return {"source": digest(Path(__file__)), "model": stamp("fixed"), "groups": stats}


if __name__ == "__main__":
    p = BASE / "dev.jsonl"
    if not p.exists():
        with ThreadPoolExecutor(6) as pool, p.open("x") as f:
            for row in pool.map(
                sim, [(k, h, s) for s in DEV for h in HEROES for k in CONFIGS]
            ):
                print(json.dumps(row), file=f)
    Path("results/graph99-pilot.json").write_text(
        encode(summarize(list(map(json.loads, p.read_text().splitlines())))) + "\n"
    )
