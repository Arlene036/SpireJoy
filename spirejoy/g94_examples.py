"""Reproduce every natural Full pickup of the setup card in the held Silent runs.

Reporting only. The names and the resulting table are never read by training.
"""

import json
from collections import Counter

from g29_usage import name, vocab
from g53_screen import execute
from g94_eval import read
from g94_play import settings
from joyrm.realized import timeline
from joyrm.settled30 import evaluate

KEY = "MASTER_PLANNER"


def count(fight):
    events, plays = timeline(fight)
    end = min((p.end for p in plays.values() if name(p.key) == KEY), default=None)
    sources = Counter()
    after = 0
    for p in plays.values():
        if p.auto:
            continue
        for j, _ in p.events.get("discard", []):
            sources[name(p.key)] += 1
            if end is not None and j > end:
                after += 1
    return (
        sources,
        after,
        sum(name(p.key) == KEY for p in plays.values()),
        sum(e[0] == "draw" and name(e[2]) == KEY for _, (_, _, _, e) in events),
    )


def examples():
    words = {i: name(t) for i, (k, t) in vocab().items() if k == "card"}
    for row in read("full")["Silent"]:
        choices = [
            (i, b, deck)
            for i, ((_, b, opt, c, j), (at, deck, *_)) in enumerate(
                zip(row["picks"], row["context57"], strict=True)
            )
            if opt[c][0] == 17 and words[opt[c][1]] == KEY and at == j
        ]
        if bool(choices) != (KEY in row["usage"]):
            raise ValueError("missing menu")
        if not choices:
            continue
        idx, floor, deck = choices[0]
        seed = row["opening"]
        cmd, env = settings("full", "Silent", seed, False)
        g = json.loads(execute(cmd, env).stdout)
        if (
            any(g[t] != row[t] for t in ("picks", "floor", "won"))
            or abs(evaluate(g, full=True)["joy"] - row["complete_j"]) > 1e-8
        ):
            raise ValueError("drift")
        sources = Counter()
        draws = used = after = 0
        start = g["completed"][idx]
        fights = len(g["bosses"]) - start
        for k in range(start, start + fights):
            src, n, u, d = count(g["bosses"][str(k)])
            sources.update(src)
            draws += d
            used += u
            after += n
        if bool(used) != ("play" in row["usage"][KEY]):
            raise ValueError("unreconciled play")
        yield (
            seed,
            floor,
            len(deck),
            row["floor"],
            fights,
            draws,
            used,
            (", ".join(f"{t} ×{v}" for t, v in sorted(sources.items())) or "—"),
            after if used else "—",
        )


if __name__ == "__main__":
    print(
        "| 开局 | 抓取楼层 | 当时牌数 | 终止楼层 | 后续战斗 | 抽到次数 | 打出次数 | 后续主动出牌内记录的弃牌事件 | 打出后当战此类事件 |"
    )
    print("|" + " --- |" * 9)
    for r in examples():
        print("| " + " | ".join(map(str, r)) + " |")
