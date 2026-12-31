"""Measure turn co-occurrence separately from linked action outcomes."""

import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g111_receipts as audit
from g26_eval import encode
from g108_receipts import audit_totals
from g114_play import file, read, settings, stamp
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw

base_observe = audit.observe


def sequences(b):
    """Count witnessed turn sequences and stricter paths to effective output."""
    events = b["events"]
    if not any(e[0] in ("discard", "burn") for _, (_, _, _, e) in events):
        return Counter()
    graph = raw(b, window(b, True), True)
    moves = {}
    previous = set()
    redraw = set()
    discards = {}
    out = Counter()
    for i, (t, _, _, e) in events:
        if t <= 0:
            continue
        row = moves.setdefault(
            t, {"discard": [], "burn": [], "auto": set(), "reuse": set()}
        )
        if e[0] == "discard":
            row["discard"].append(i)
            discards[e[1]] = t
            redraw.discard(e[1])
        if e[0] == "burn":
            row["burn"].append(i)
            discards.pop(e[1], None)
            redraw.discard(e[1])
        if e[0] == "draw":
            discards.pop(e[1], None)
            if e[1] in previous and not e[3]:
                redraw.add(e[1])
        if e[0] == "play":
            if discards.pop(e[1], None) == t and e[3]:
                row["auto"].add(i)
            if e[1] in redraw and row["burn"]:
                arrival = graph["arrivals"][i]
                if (
                    arrival
                    and arrival[0] == t
                    and arrival[1] == "extra"
                    and arrival[2] is not None
                    and arrival[2] > row["burn"][0]
                ):
                    row["reuse"].add(i)
            redraw.discard(e[1])
            previous.add(e[1])
    for t, row in moves.items():
        hits = [
            (i, n)
            for i, n, amt in graph["ledger"]
            if events[i][1][0] == t and events[i][1][3][0] == "hit" and amt > 0
        ]
        ancestors = set()
        stack = [n for _, n in hits]
        while stack:
            n = stack.pop()
            if n not in ancestors and events[n][1][0] == t:
                ancestors.add(n)
                stack.extend(graph["parents"][n])
        for first, via in [("discard", "auto"), ("burn", "reuse")]:
            if row[first]:
                out[first + "_turns"] += 1
                out[first + "_then_hit"] += int(any(i > row[first][0] for i, _ in hits))
                out[via + "_turns"] += int(bool(row[via]))
                out[via + "_to_hit"] += int(bool(ancestors & row[via]))
    return out


def observe(g):
    info, counts = base_observe(g)
    paths = Counter()
    for b in g["bosses"].values():
        paths.update(sequences(b))
    counts.update(paths)
    for k, n in paths.items():
        counts[k + "_runs"] += int(n > 0)
    return info, counts


def finalize(k, result):
    audit_totals(result["strikes"])
    result["dependencies"]["g114_receipts.py"] = digest(Path(__file__))
    Path(f"results/graph114-{k}-receipts.json").write_text(encode(result) + "\n")


def binding():
    return patch.multiple(
        audit,
        observe=observe,
        file=file,
        read=read,
        settings=settings,
        stamp=stamp,
        finalize=finalize,
    )


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for k in sys.argv[2:]:
            audit.report(k, int(sys.argv[1]))
