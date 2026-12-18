"""Stratify first-disagreement forks by the kind of switch, without filtering outcomes."""

import json
from collections import Counter
from pathlib import Path

from g7_forks import (
    DEST,
    GRAPH,
    OUT,
    RESULT,
    ROLES,
    STARTS,
    Joy16RewardModel,
    Pulse,
    load_vocab,
    observe_run,
    read,
    select,
    write,
)


def main():
    vocab = load_vocab()
    judge = Joy16RewardModel()
    roles = json.loads(GRAPH.read_text())["roles"]
    stats = {k: Counter() for k in ["take", "skip", "swap"]}
    for s in STARTS:
        for h in ROLES:
            (g,) = read(OUT / "active" / f"{h}-{s}.gz")
            root = select(g)
            if not root:
                continue
            j, (off, on) = root
            menu = g["picks"][j][2]
            kind = (
                "skip"
                if menu[on][0] == 18
                else "take"
                if menu[off][0] == 18
                else "swap"
            )
            stats[kind].update(n=1)
            for tag, i in (("off", off), ("on", on)):
                (x,) = read(DEST / f"{h}-{s}-{i}.gz")
                x.pop("kg")
                row = observe_run(x, h, "joy16", judge, Pulse(h), vocab, roles)
                stats[kind].update(
                    {tag + "_" + k: row[k] for k in ("wins", "high", "reward")}
                )
    report = json.loads(RESULT.read_text())["results"]
    for i, tag in enumerate(("off", "on")):
        for j, k in enumerate(("wins", "high", "reward")):
            if (
                abs(
                    sum(v[tag + "_" + k] for v in stats.values())
                    - sum(x["doses"][i][j] for x in report.values())
                )
                > 1e-6
            ):
                raise ValueError("lost root")
    print(stats)
    write(Path("results/graph7-split.json"), stats)


if __name__ == "__main__":
    main()
