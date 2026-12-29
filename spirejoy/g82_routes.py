"""Post-hoc map counterfactuals. Never use the fatal continuation for ranking."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g65_panel import paired
from g82_eval import file, read
from g82_play import BASE, settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

N = 64
KEY = "prior"


def transfer(values, p):
    """Select a route on one stream, evaluate only on the other one."""
    v = np.asarray(values)
    if v.shape != (2, len(p), 4) or len(p) < 2 or not np.isclose(sum(p), 1):
        raise ValueError("bad intervention")
    result = {}
    for i, k in enumerate(("next_two", "further", "act1", "joy")):
        shifts = []
        for x, y in (v, v[::-1]):
            mask = x[:, i] == x[:, i].max()
            shifts.append((mask / mask.sum() - p) @ y)
        result[k] = np.mean(shifts, axis=0).tolist()
    return result


def probe(r):
    c, e = settings(KEY, r["hero"], r["opening"], False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    last = len(g["bosses"]) - 1
    fatal = g["bosses"][str(last)]
    if (
        fatal["room"] != "elite"
        or fatal["cleared"]
        or fatal["act"] != 1
        or r["picks"] != g["picks"]
        or r["floor"] != g["floor"]
    ):
        raise ValueError("changed case")
    out = {"hero": r["hero"], "opening": r["opening"], "menu": False}
    candidates = [i for i, (k, _, n) in enumerate(g["trace54"]) if k == 9 and n > 1]
    if not candidates:
        return out
    j = candidates[-1]
    first = offset(g, j, False)
    _, idx, n = g["trace54"][j]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "sweep"
        c[5:7] = ["sweep", path, str(j)]
        e.update(SPIRE_FORK53="9", SPIRE_REPS53="3")
        ref, *options = map(json.loads, execute(c, e).stdout.splitlines())
        snap = next(z for z in decode(path) if z["index"] == j)
    if (
        snap["a"] != idx
        or ref["trace54"] != g["trace54"]
        or options[idx]["picks"] != [v for v in g["picks"] if v[-1] > j]
        or any(options[idx][k] != g[k] for k in ("bosses", "floor", "deck", "won"))
        or [a["fork"] for a in options]
        != [[j, 1, u, i, n] for u in range(3) for i in range(n)]
    ):
        raise ValueError("unmatched fork")
    logits = np.asarray(snap["logits"], dtype=float)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    trials = []
    avoid = []
    for a in options:
        if (
            a["practice"]
            or a["retry"]
            or any(a["bosses"][str(i)] != g["bosses"][str(i)] for i in range(first))
        ):
            raise ValueError("history changed")
        fights = [a["bosses"][str(i)] for i in range(first, len(a["bosses"]))]
        v = evaluate(a, full=True)
        trials.append(
            [
                int(
                    all(b["cleared"] for b in fights[:2])
                    and (len(fights) >= 2 or a["won"])
                ),
                int(a["floor"] > r["floor"]),
                int(v["acts"] >= 1),
                v["joy"],
            ]
        )
        avoid.append(int(fights[0]["room"] != "elite"))
    x = np.asarray(trials).reshape(3, n, 4)
    out.update(
        menu=True,
        immediate=first == last,
        positions=last - first,
        options=n,
        avoids=int(first == last and any(avoid[:n])),
        rescued=int(x[0, :, 1].max()),
        passed=int(x[0, :, 2].max()),
        caps=sum("cap" in a for a in options),
        repeat=transfer(x[1:], p),
    )
    return out


def summarize(data, total):
    c = Counter()
    for r in data:
        c.update(
            {
                k: int(r[k])
                for k in (
                    "menu",
                    "immediate",
                    "avoids",
                    "rescued",
                    "passed",
                    "options",
                    "caps",
                )
                if k in r
            }
        )
    eligible = [r for r in data if r["menu"]]
    return {
        "fatal": total,
        "examined": len(data),
        "totals": c,
        "intervening": Counter(str(r["positions"]) for r in eligible),
        "transfer": {
            name: [paired([r["repeat"][name][i] for r in eligible]) for i in range(4)]
            for name in ("next_two", "further", "act1", "joy")
        },
    }


def main(workers):
    cases = {h: [r for r in v if r["stop"] == "1_elite"] for h, v in read(KEY).items()}
    ids = [r for h in HEROES for r in cases[h][:N]]
    source = {
        "actor": stamp(KEY),
        "file": digest(file(KEY)),
        "code": digest(Path(__file__)),
    }
    dest = BASE / "route.jsonl"
    rows = []
    if dest.exists():
        with dest.open() as f:
            if json.loads(next(f)) != source:
                raise ValueError("source drift")
            rows = list(map(json.loads, f))
    with ThreadPoolExecutor(workers) as pool, dest.open("a") as f:
        if not f.tell():
            print(encode(source), file=f)
        for row in pool.map(probe, ids[len(rows) :]):
            rows.append(row)
            print(encode(row), file=f, flush=True)
            if len(rows) % 16 == 0:
                print(len(rows), flush=True)
    if any(
        (r["hero"], r["opening"]) != (t["hero"], t["opening"])
        for r, t in zip(rows, ids, strict=True)
    ):
        raise ValueError("changed ordering")
    report = {
        **source,
        "records": digest(dest),
        "heroes": {
            h: summarize([r for r in rows if r["hero"] == h], len(cases[h]))
            for h in HEROES
        },
    }
    Path("results/graph82-routes.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
