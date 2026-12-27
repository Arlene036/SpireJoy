"""Post-hoc use of cards selected by the graph multiplier control."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g54_usage import REPORT, inspect
from g60_boost import CONFIG
from g60_play import settings
from g60_policy import BASE
from v8_collect import digest


def configure(actor, hero, opening, audit):
    cmd, env = settings("full", hero, opening, audit)
    env["SPIRE_RELATION"] = str(CONFIG)
    return cmd, env


def check(job):
    h, r, names = job
    return h, inspect("boost", h, r, names, configure=configure, sampled=True)


def main():
    p = BASE / "boost-results.jsonl"
    lock = json.loads(Path("results/graph60-boost.json").read_text())
    if (
        digest(p) != lock["records"]
        or json.loads(CONFIG.read_text())["coefficients"] != lock["coefficients"]
    ):
        raise ValueError("mismatched control")
    vocab = load_vocab()
    ids = {
        k: [
            i
            for i, (kind, name) in vocab.items()
            if kind == "card" and name.removesuffix("_CARD") == k
        ]
        for k in REPORT
    }
    jobs = []
    for i, r in enumerate(map(json.loads, p.read_text().splitlines())):
        got = {m[a][1] for _, _, m, a, _ in r["picks"] if m[a][0] == 17}
        names = {k: v for k, v in ids.items() if got.intersection(v)}
        if names:
            jobs.append((HEROES[i % 2], r, names))
    out = {h: {k: Counter() for k in REPORT} for h in HEROES}
    with ThreadPoolExecutor(4) as pool:
        for h, counts in pool.map(check, jobs):
            for k, d in counts.items():
                out[h][k].update(d)
    out.update(records=digest(p), code=digest(Path(__file__)))
    Path("results/graph60-boost-usage.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
