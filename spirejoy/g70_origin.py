"""Post-protocol diagnostic. Replay the untrained actor with identical inference."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g53_screen import execute
from g65_panel import paired
from g70_eval import file, read
from g70_play import BASE, TEST, configured, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest

FOLDER = Path("runs/g66/full/step0")
CACHE = BASE / "origin.json"
METRICS = ("act1", "act2", "won", "complete_j", "floor", "cap")


def lineage():
    weights = identity(FOLDER)
    if (
        weights
        != json.loads((FOLDER.parent / "training.json").read_text())["weights"]["0"]
    ):
        raise ValueError("invalid initialization")
    src = stamp("base")
    return {"code": digest(Path(__file__)), "weights": weights, "reference": src}


def sample(job):
    h, s = job
    cmd, e = configured(FOLDER, h, s, STREAM, "split", "unit", True, True)
    g = json.loads(execute(cmd, e).stdout)
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"]
        or ("cap" in g and (g["cap"][0] != "turns" or g["won"]))
    ):
        raise ValueError("nonstandard run")
    if any(p[7] is not None for p in g["probes51"]):
        raise ValueError("deterministic override")
    z = evaluate(g, full=True)
    return {
        "hero": h,
        "opening": s,
        "act1": int(z["acts"] >= 1),
        "act2": int(z["acts"] >= 2),
        "won": int(z["won"]),
        "complete_j": z["joy"],
        "floor": g["floor"],
        "cap": int("cap" in g),
    }


def jobs():
    return [(h, s) for s in TEST for h in HEROES]


def collect(workers):
    source = lineage()
    if not CACHE.exists():
        with ProcessPoolExecutor(workers) as pool:
            data = list(pool.map(sample, jobs()))
        tmp = CACHE.with_suffix(".partial")
        tmp.write_text(encode({"source": source, "data": data}))
        tmp.replace(CACHE)
    data = rows()
    for h in HEROES:
        print(h, {k: sum(r[k] for r in data[h]) for k in METRICS})


def rows():
    obj = json.loads(CACHE.read_text())
    data = obj["data"]
    if (
        obj["source"] != lineage()
        or [(r["hero"], r["opening"]) for r in data] != jobs()
    ):
        raise ValueError("stale runs")
    return {h: [r for r in data if r["hero"] == h] for h in HEROES}


def report():
    ref = json.loads(Path("results/graph70.json").read_text())
    if ref["training"]["full"]["weights"]["0"] != lineage()["weights"]:
        raise ValueError("training initialization mismatch")
    data = {"zero": rows(), **{k: read(k) for k in ("full", "base", "win")}}
    if any(digest(file(k)) != ref["files"][k] for k in data if k != "zero"):
        raise ValueError("changed policy records")
    out = {
        "origin": lineage()["weights"],
        "runs": digest(CACHE),
        "controls": digest(Path("results/graph70.json")),
        "summary": {},
    }
    for h in HEROES:
        out["summary"][h] = {
            "count": len(TEST),
            "sums": {
                k: {m: sum(r[m] for r in d[h]) for m in METRICS}
                for k, d in data.items()
            },
            "differences": {
                k + "-zero": {
                    m: paired(
                        [
                            x[m] - y[m]
                            for x, y in zip(data[k][h], data["zero"][h], strict=True)
                        ]
                    )
                    for m in METRICS
                }
                for k in ("base", "full", "win")
            },
        }
    Path("results/graph70-origin.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        collect(int(sys.argv[1]))
