"""Post-test card-use review on matched runs. No decisions enter policy fitting."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g53_screen import execute
from g54_choices import REPS, compare, events_after
from g54_usage import REPORT, inspect
from g57_context import GRAPH, SUPPORT
from g58_case import inspect as opportunities
from g58_case import support_examples
from g68_support import measure, totals
from g73_eval import file, read, settings
from g73_play import ARMS, BASE
from v8_collect import digest

KEYS = ("full", "win", "bare", "off", "mean", "all", "future", "prior", "boost")


def replay(job):
    k, h, r, names = job
    usage = inspect(*job, configure=settings, sampled=True)
    if "MASTER_PLANNER" in names:
        g = json.loads(execute(*settings(k, h, r["opening"], False)).stdout)
        if any(g[t] != r[t] for t in ("won", "floor", "picks")):
            raise ValueError("wrong replay")
        for fight in g["bosses"].values():
            events = events_after(fight, "MASTER_PLANNER")
            if events is not None:
                usage["MASTER_PLANNER"].update(fights=1)
                usage["MASTER_PLANNER"].update(events)
    return usage, opportunities(job, configure=settings)


def first_opportunity(job):
    """Keep unresolved event boundaries out of the post-hoc causal comparison."""
    for attempt in range(2):
        try:
            return compare(job, configure=settings, sampled=True)
        except RuntimeError as error:
            if "ambiguous boss boundary" not in str(error):
                raise
            if attempt:
                hero, _, name, _ = job
                return [name, hero, "ambiguous_boundary"]


def save(name, data):
    Path(f"results/graph73-{name}.json").write_text(encode(data) + "\n")


def collect(k, n):
    if k not in KEYS or ARMS[k].greedy:
        raise ValueError(k)
    vocab = load_vocab()
    ids = {
        key: [
            i
            for i, (t, v) in vocab.items()
            if t == "card" and v.removesuffix("_CARD") == key
        ]
        for key in REPORT
    }
    by = read(k)
    todo = []
    for h, rs in by.items():
        for r in rs:
            names = {
                name: v
                for name, v in ids.items()
                if "picked" in r["usage"].get(name, [])
            }
            if names:
                todo.append((k, h, r, names))
    counts = {name: Counter() for name in REPORT}
    heroes = {h: {name: Counter() for name in REPORT} for h in HEROES}
    cases = {h: {name: Counter() for name in REPORT} for h in HEROES}
    with ProcessPoolExecutor(n) as pool:
        for (_, h, _, _), (u, v) in zip(todo, pool.map(replay, todo), strict=True):
            for name, tally in u.items():
                counts[name].update(tally)
                heroes[h][name].update(tally)
                cases[h][name].update(v[name])
        if k == "full":
            jobs = [
                (h, r, name, v) for _, h, r, names in todo for name, v in names.items()
            ]
            rows = list(pool.map(first_opportunity, jobs))
            save(
                "choices",
                {
                    "rows": rows,
                    "reps": REPS,
                    "source": digest(file(k)),
                    "fields": ["fight", "acts", "win", "J", "floor"],
                },
            )
    result = {
        "usage": {"records": digest(file(k)), "counts": counts, "heroes": heroes},
        "case": {
            "source": digest(file(k)),
            "examples": support_examples(by["Silent"], vocab),
            **cases,
        },
    }
    (BASE / f"{k}-cases.json").write_text(encode(result))
    print(k, len(todo), flush=True)


def report():
    cases = {k: json.loads((BASE / f"{k}-cases.json").read_text()) for k in KEYS}
    vocab = load_vocab()
    groups = json.loads(GRAPH.read_text())["roles"]
    out = {"roles": SUPPORT, "source": digest(GRAPH), "files": {}}
    for k in KEYS:
        out[k] = {}
        for h, runs in read(k).items():
            tally = totals(
                [m for r in runs for m in measure(r, vocab, groups, SUPPORT)]
            )
            # The logged offset includes temperature and the card-mass normalizer.
            # Only scale 1 represents this actor.
            for v in tally.values():
                v["expected"] = v["expected"][1]
                del v["any_bonus"]
            out[k][h] = tally
        out["files"][k] = digest(file(k))
        if k in cases and cases[k]["usage"]["records"] != digest(file(k)):
            raise ValueError("changed test runs")
    save("context", out)
    for name in ("usage", "case"):
        save(name, {k: v[name] for k, v in cases.items()})


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        report()
    else:
        for key in sys.argv[2:]:
            collect(key, int(sys.argv[1]))
