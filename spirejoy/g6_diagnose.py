"""After evaluation only. Compare conditional picks with observable subsequent activations."""

from collections import Counter
from pathlib import Path

import numpy as np

from g5_evidence import selected
from g6_evidence import outcome
from g6_high import EXTRA, NAME, trained
from g6_panel import ARMS, PANEL, validate
from g6_run import ROLES, graph, read, write

DEST = Path("results/graph6-diagnostics.json")


def planner(g):
    seen = False
    stats = Counter()
    for p, (_, held, _, z) in zip(g["picks"], g["kg"], strict=True):
        if selected(p) != "MASTER_PLANNER" or seen:
            continue
        seen = True
        n = sum(c in graph()["sources"]["MASTER_PLANNER"][0] for c in held)
        stats.update(
            runs=1,
            switched=int(np.argmax(z) != p[3]),
            preceded=int(n > 0),
            wins=int(g["won"]),
        )
    if not seen or not g["won"]:
        return stats
    for b in g["bosses"].values():
        previous = set()
        active = False
        stats.update(bosses=1)
        for _, (_, _, _, a) in b["events"]:
            if a[0] == "discard":
                stats.update(discards=1, discards_after=int(active))
            if a[0] != "play":
                continue
            if a[2] == "MASTER_PLANNER":
                if not active:
                    stats.update(activated=1)
                active = True
            elif a[3]:
                if active:
                    stats.update(later_auto=1, unseen_auto=int(a[1] not in previous))
                else:
                    previous.add(a[1])
                    stats.update(earlier_auto=1)
    return stats


def support(g):
    """Count affected menus with unfilled groups, not absence of actual synergy."""
    graph_data = graph()
    stats = Counter()
    for p, (_, held, _, z) in zip(g["picks"], g["kg"], strict=True):
        if p[3] == np.argmax(z):
            continue
        name = selected(p)
        needs = [r for r in graph_data["sources"].get(name, []) if r]
        if not needs:
            stats.update(unknown=1)
        else:
            matched = sum(bool(set(held).intersection(group)) for group in needs)
            stats.update(
                known=1, empty=int(not matched), all_present=int(matched == len(needs))
            )
    return stats


def main():
    trained()
    result = {}
    for k in (*ARMS, NAME):
        src = EXTRA if k == NAME else validate(k)
        result[k] = {}
        for h in ROLES:
            row = result[k][h] = {
                u: Counter() for u in ("supports", "links", "witnesses", "planner")
            }
            for s in PANEL:
                (g,) = read(src / f"{h}-{s}.gz")
                row["supports"].update(support(g))
                a, b = outcome(g)
                row["links"].update(a)
                row["witnesses"].update(b)
                if h == "Silent":
                    row["planner"].update(planner(g))
            if (
                row["links"]["swaps"]
                != row["supports"]["known"] + row["supports"]["unknown"]
            ):
                raise ValueError("lost switch")
    write(DEST, result)
    print(result["strong"]["Silent"]["planner"])


if __name__ == "__main__":
    main()
