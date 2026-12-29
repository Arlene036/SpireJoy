"""Paired from-floor-one evaluation. No training restarts allowed."""

import json
import sys

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g65_panel import paired
from g67_eval import replay as evaluate
from g83_diverge import summarize
from g83_eval import file as original
from g83_eval import read as reference
from g83_play import ARMS, BASE, TEST
from g83_play import settings as standard
from g83_play import stamp as actor
from v8_collect import digest

GRAPH = BASE / "double.json"


def settings(key, h, s):
    if key != "double":
        raise ValueError(key)
    c, e = standard("full", h, s)
    e["SPIRE_RELATION"] = str(GRAPH)
    return c, e


def stamp(k):
    return {
        "parent": actor("full"),
        "coefficients": digest(GRAPH),
        "code": digest(Path(__file__)),
        "variant": k,
    }


def replay(job):
    return evaluate(job, settings, {"double": ARMS["full"]})


def jobs(key):
    return [(key, h, s) for s in TEST for h in HEROES]


def file(key):
    return BASE / (key + ".jsonl")


def records(key, p, partial=False):
    with p.open() as f:
        if json.loads(next(f)) != stamp(key):
            raise ValueError("changed settings")
        data = list(map(json.loads, f))
    todo = jobs(key)
    if partial:
        todo = todo[: len(data)]
    if [(key, r["hero"], r["opening"]) for r in data] != todo:
        raise ValueError("different openings")
    return data


def read(key):
    a = records(key, file(key))
    return {h: [r for r in a if r["hero"] == h] for h in HEROES}


def play(key, n):
    if file(key).exists():
        read(key)
        return
    tmp = file(key).with_suffix(".partial")
    prev = records(key, tmp, True) if tmp.exists() else []
    with ProcessPoolExecutor(n) as pool, tmp.open("a") as f:
        if not prev and not f.tell():
            print(encode(stamp(key)), file=f)
        for i, v in enumerate(pool.map(replay, jobs(key)[len(prev) :]), len(prev) + 1):
            if v["cap"] and replay((key, v["hero"], v["opening"])) != v:
                raise ValueError("unverified cap")
            print(encode(v), file=f, flush=True)
            if i % 500 == 0:
                print(key, i, flush=True)
    data = records(key, tmp)
    tmp.replace(file(key))
    print(
        key,
        [
            (
                sum(x["act1"] for x in a),
                sum(x["act2"] for x in a),
                sum(x["won"] for x in a),
            )
            for a in (data[::2], data[1::2])
        ],
        flush=True,
    )


def main(n):
    _, env = standard("full", "Silent", 0)
    g = json.loads(Path(env["SPIRE_RELATION"]).read_text())
    g["coefficients"] = [2 * v for v in g["coefficients"]]
    GRAPH.write_text(encode(g))
    play("double", n)
    vocab = load_vocab()
    doc = {
        **stamp("double"),
        "reference": digest(original("full")),
        "log": digest(file("double")),
        "heroes": {},
    }
    current, prev = read("double"), reference("full")
    for h in HEROES:
        a, b = current[h], prev[h]
        fields = ("act1", "act2", "won", "complete_j", "cap")
        doc["heroes"][h] = {
            "totals": {t: sum(x[t] for x in a) for t in fields},
            "deltas": {
                t: paired([x[t] - y[t] for x, y in zip(a, b, strict=True)])
                for t in fields
            },
            "changes": summarize(zip(b, a, strict=True), 2, vocab),
        }
    Path("results/graph83-double.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
