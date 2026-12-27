"""Replay strict and amplified-graph acquisitions. Never feed the filters into PPO."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g54_choices import events_after
from g54_usage import REPORT, inspect
from g61_eval import file, read
from g61_play import settings
from g61_stages import load
from g61_stages import settings as early
from v8_collect import digest


def config(k, h, s, audit=False):
    return early(k, h, s) if k == "strict" else settings(k, h, s, audit)


def replay(job):
    k, h, r, names = job
    out = inspect(k, h, r, names, configure=config, sampled=True)
    if "MASTER_PLANNER" in names:
        g = json.loads(execute(*config(k, h, r["opening"])).stdout)
        if any(g[t] != r[t] for t in ("won", "floor", "picks")):
            raise ValueError("wrong replay")
        v = out["MASTER_PLANNER"]
        for fight in g["bosses"].values():
            x = events_after(fight, "MASTER_PLANNER")
            if x is not None:
                v.update(fights=1)
                v.update(x)
    return h, out


def main():
    vocab = load_vocab()
    ids = {
        n: [
            i
            for i, (t, s) in vocab.items()
            if t == "card" and s.removesuffix("_CARD") == n
        ]
        for n in REPORT
    }
    summary = {"source": digest(Path(__file__)), "files": {}}
    with ThreadPoolExecutor(4) as pool:
        for k, by in (("strict", load("strict")), ("boost", read("boost"))):
            summary["files"][k] = digest(file(k))
            tally = summary[k] = {h: {n: Counter() for n in REPORT} for h in by}
            todo = []
            for h, rs in by.items():
                for r in rs:
                    chosen = {o[a][1] for _, _, o, a, _ in r["picks"] if o[a][0] == 17}
                    names = {n: v for n, v in ids.items() if chosen.intersection(v)}
                    if names:
                        todo.append((k, h, r, names))
            for h, out in pool.map(replay, todo):
                for n, x in out.items():
                    tally[h][n].update(x)
            print(k, tally["Silent"]["MASTER_PLANNER"], flush=True)
    Path("results/graph61-execution.json").write_text(encode(summary) + "\n")


if __name__ == "__main__":
    main()
