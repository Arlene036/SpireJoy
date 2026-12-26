"""Evaluation-only sensitivity to a dynamic effect flag on the candidate token."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import exp
from pathlib import Path
from statistics import mean

from g26_eval import encode
from g43_cases import EXE, build, replay
from g43_eval import lock, read
from v8_collect import digest


def probability(logits, flags):
    w = [exp(x - max(logits)) for x in logits]
    return sum(x for x, f in zip(w, flags, strict=True) if f) / sum(w)


def events(decisions, game):
    out = []
    counts = Counter((f, n) for f, n, *_ in decisions)
    for f, n, hand, z, c, m, flags, control in decisions:
        if not (len(m) >= 2 and len(m) == len(hand) and all(len(v) == 1 for v in m)):
            continue
        battle = game["bosses"][str(f)]
        ev = battle["events"]
        if n >= len(ev) or ev[n][1][3][0] != "discard":
            continue
        # Omit multi-selection windows. A second pending selection can share the same event offset.
        if counts[f, n] != 1 or (n + 1 < len(ev) and ev[n + 1][1][3][0] == "discard"):
            continue
        marked = sum(map(bool, flags))
        if marked == 0 or marked == len(flags):
            continue
        uid = ev[n][1][3][1]
        coverage = set(hand) & set(battle["observed"][n][1])
        nxt = ev[n + 1][1][3] if n + 1 < len(ev) else []
        out.append(
            {
                "battle": f,
                "index": n,
                "selected": int(bool(flags[c])),
                "top": int(bool(flags[z.index(max(z))])),
                "immediate": int(
                    len(nxt) >= 4 and nxt[0] == "play" and nxt[1] == uid and nxt[3]
                ),
                "uniform": marked / len(flags),
                "prob": probability(z, flags),
                "shadow": probability(control, flags),
                "recorded": int(uid in coverage),
            }
        )
    return out


def trial(actor, row):
    g, decisions = replay(actor, row["opening"])
    if row["picks"] != g["picks"] or row["floor"] != g["floor"]:
        raise ValueError("unexpected trajectory")
    return events(decisions, g)


def aggregate(groups):
    rows = [r for group in groups for r in group]
    return {
        "runs": len(groups),
        "with_choice": sum(bool(g) for g in groups),
        "n": len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("selected", "top", "immediate", "recorded")
        },
        **{
            k: mean(r[k] for r in rows) if rows else None
            for k in ("uniform", "prob", "shadow")
        },
    }


def run(n):
    result = {
        "runner": digest(EXE),
        "source": digest(Path(__file__)),
        "probe": digest(Path("g43_cases.py")),
    }
    with ThreadPoolExecutor(n) as pool:
        for k in ("strict43", "rank43", "practice43", "combine43"):
            data = read(k)["Silent"]
            groups = list(pool.map(partial(trial, k), data))
            result[k] = {
                "lock": lock(k),
                "summary": aggregate(groups),
            }
            print(k, result[k]["summary"], flush=True)
    Path("results/graph43-choices.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    build()
    run(int(sys.argv[1]))
