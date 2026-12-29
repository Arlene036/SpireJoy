"""Run paired, simulator-only search development checks before training."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from g26_eval import HEROES, STREAM, encode
from g53_screen import execute
from g79_play import configured as parent
from g80_mix import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest

BASE = Path("runs/g80")
DEV = range(200010000, 200010160)
ROOT = Path("runs/g79/strict/step128")
MODES = {"old": 33, "none": 60, "soft": 35, "deep": 36, "guard": 37, "long": 38}


def configured(f, h, s, stream, plan, mode, graph=True, audit=False):
    c, e = parent(f, h, s, stream, "block", mode, graph, audit)
    c[0] = BIN
    if plan == "none":
        # All worlds return an identical zero bias. Retain legal menu evidence.
        e["SPIRE_BLIND51"] = "3,1,30,110,130,150,60,4"
        e["SPIRE_EXTRA54"] = "0"
    else:
        e["SPIRE_BLIND51"] = f"3,4,30,110,130,150,{MODES[plan]},4"
        if plan in ("deep", "long"):
            e["SPIRE_EXTRA54"] = "85"
    return c, e


def one(task):
    k, h, s = task
    cmd, env = configured(ROOT, h, s, STREAM, k, "unit")
    check = s < DEV.start + 2
    if check:
        env["SPIRE_CHECK51"] = "1"
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"]
        or "cap" in g
        and g["cap"][0] != "turns"
    ):
        raise ValueError("invalid run")
    if check and k == "old":
        ref = json.loads(execute(*parent(ROOT, h, s, STREAM, "block", "unit")).stdout)
        if any(ref[t] != g[t] for t in ("picks", "bosses", "floor", "won", "probes51")):
            raise ValueError("different search")
    if k == "none" and any(any(any(a) for a in r[5]) for r in g["probes51"]):
        raise ValueError("nonzero search bonus")
    x = evaluate(g, full=True)
    return [
        k,
        h,
        s,
        int(x["acts"] >= 1),
        int(x["acts"] >= 2),
        int(x["won"]),
        x["joy"],
        g["floor"],
    ]


def main(n):
    jobs = [(k, h, s) for s in DEV for k in MODES for h in HEROES]
    header = {
        "code": digest(Path(__file__)),
        "mix": digest(Path("g80_mix.py")),
        "binary": digest(BIN),
        "actor": digest(ROOT / "scratch.pt"),
    }
    target = BASE / "dev.jsonl"
    if not target.exists():
        target.write_text(encode(header) + "\n")
    lead, *rows = map(json.loads, target.read_text().splitlines())
    if lead != header or [tuple(r[:3]) for r in rows] != jobs[: len(rows)]:
        raise ValueError("stale dev")
    with ThreadPoolExecutor(n) as pool, target.open("a") as out:
        for x in pool.map(one, jobs[len(rows) :]):
            print(encode(x), file=out, flush=True)
            rows.append(x)
            if len(rows) % 240 == 0:
                print(len(rows), flush=True)
    results = {}
    for k in MODES:
        results[k] = {}
        for h in HEROES:
            rs = [r for r in rows if r[0] == k and r[1] == h]
            results[k][h] = {
                "n": len(rs),
                "pass1": sum(r[3] for r in rs),
                "pass2": sum(r[4] for r in rs),
                "wins": sum(r[5] for r in rs),
                "J": fmean(r[6] for r in rs),
                "floor": fmean(r[7] for r in rs),
            }
        print(k, results[k])
    Path("results/graph80-dev.json").write_text(
        encode({"source": header, "records": digest(target), "results": results}) + "\n"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
