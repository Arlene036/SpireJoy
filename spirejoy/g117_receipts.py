"""Verify full-game receipts without using any player choices or labels."""

import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g111_receipts as audit
from g26_eval import encode
from g108_receipts import audit_totals
from g116_receipts import observe as base_observe
from g117_play import file, read, settings, stamp
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def reuse_after_burn(events, graph):
    # Sequence evidence only. Never infer that the exhaust caused the later attack.
    paid = {
        n
        for i, n, a in graph["ledger"]
        if n is not None and a > 0 and events[i][1][3][0] == "hit"
    }
    seen = set()
    names = set()
    burned = False
    redrawn = set()
    flags = Counter()
    for i, (turn, _, _, e) in events:
        if turn < 1:
            continue
        if e[0] == "burn":
            burned = True
            flags["burn_seen"] = 1
        if e[0] == "draw" and e[1] in seen and burned:
            redrawn.add(e[1])
        if e[0] != "play":
            continue
        uid, card = e[1:3]
        if burned and i in paid:
            flags["after_burn_hit"] = 1
            if card in names:
                flags["after_burn_name"] = 1
            if uid in seen:
                flags["after_burn_instance"] = 1
                if uid in redrawn:
                    flags["after_burn_redraw"] = 1
        seen.add(uid)
        names.add(card)
        redrawn.discard(uid)
    return flags


def observe(game):
    info, c = base_observe(game)
    path = []
    for j in range(len(game["bosses"])):
        b = game["bosses"][str(j)]
        seq = reuse_after_burn(b["events"], raw(b, window(b, True), True))
        c.update(seq)
        path.append(seq)
    for k in (
        "burn_seen",
        "after_burn_hit",
        "after_burn_name",
        "after_burn_instance",
        "after_burn_redraw",
    ):
        c[k + "_runs"] += int(any(t[k] for t in path))
        c[k + "_successive"] += int(any(x[k] and y[k] for x, y in pairwise(path)))
    return info, c


def finalize(k, result):
    audit_totals(result["strikes"])
    for f in (
        "g117_receipts.py",
        "g116_receipts.py",
        "g114_receipts.py",
        "joyrm/late115.py",
    ):
        result["dependencies"][f] = digest(Path(f))
    Path(f"results/graph117-{k}-receipts.json").write_text(encode(result) + "\n")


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
