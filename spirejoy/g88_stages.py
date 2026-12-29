"""Exploratory checkpoint comparison on the same evaluation seeds, no model selection."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

from g26_eval import HEROES, encode
from g28_eval import contrast
from g67_eval import replay as evaluate
from g88_eval import file, read
from g88_play import ARMS, BASE, TEST, settings, stamp
from v8_collect import digest

PATHS = {"init": BASE / "full/step0", "post": BASE / "full/post"}
METRICS = ("act1", "act2", "won", "complete_j", "floor", "met_boss", "met_elite", "cap")


def configure(k, h, s):
    cmd, env = settings("base", h, s)
    f = PATHS[k]
    for i in (1, 2, -1):
        cmd[i] = f / Path(cmd[i]).name
    if digest(f / "edges.json") != digest(Path(env["SPIRE_RELATION"])):
        raise ValueError("graph changed")
    env["SPIRE_RELATION"] = str(f / "edges.json")
    return cmd, env


def lock(k):
    return {
        "base": stamp("base"),
        "source": digest(Path(__file__)),
        "model": {
            f: digest(PATHS[k] / f)
            for f in ("build.e2ew", "combat.e2ew", "edges.json", "scratch.pt")
        },
    }


def slim(r):
    return {t: r[t] for t in ("hero", "opening", *METRICS)}


def play(job):
    k = job[0]
    r = evaluate(job, configure, {k: ARMS["base"]})
    if r["cap"] and r != evaluate(job, configure, {k: ARMS["base"]}):
        raise ValueError("unverified cap")
    return slim(r)


def run(k, n):
    p = file(k)
    tag = lock(k)
    jobs = [(k, h, s) for s in TEST for h in HEROES]
    tmp = p.with_suffix(".partial")
    data = []
    if tmp.exists() or p.exists():
        with (p if p.exists() else tmp).open() as f:
            if json.loads(next(f)) != tag:
                raise ValueError("different checkpoint")
            data = list(map(json.loads, f))
    if not p.exists() and n:
        with ProcessPoolExecutor(n) as pool, tmp.open("a") as f:
            if not f.tell():
                print(encode(tag), file=f)
            for x in pool.map(play, jobs[len(data) :]):
                print(encode(x), file=f, flush=True)
                data.append(x)
                if len(data) % 500 == 0:
                    print(k, len(data), flush=True)
        tmp.replace(p)
    if [(k, r["hero"], r["opening"]) for r in data] != jobs:
        raise ValueError("invalid case list")
    return {h: [x for x in data if x["hero"] == h] for h in HEROES}


def summary(n, final):
    data = {k: run(k, n) for k in PATHS}
    for k in ["base", "full"] if final else ["base"]:
        data[k] = read(k)
    diffs = [("base", "init"), ("post", "base")]
    if final:
        diffs.append(("full", "post"))
    out = {
        "code": digest(Path(__file__)),
        "checkpoints": {k: lock(k) for k in PATHS},
        "files": {k: digest(file(k)) for k in data},
        "n": len(TEST),
        "sums": {
            k: {h: {t: sum(r[t] for r in z[h]) for t in METRICS} for h in HEROES}
            for k, z in data.items()
        },
        "diff": {
            a + "-" + b: {h: contrast(data[a][h], data[b][h], METRICS) for h in HEROES}
            for a, b in diffs
        },
    }
    print(out["sums"], flush=True)
    if final:
        Path("results/graph88-stages.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    summary(int(sys.argv[1]), "--final" in sys.argv)
