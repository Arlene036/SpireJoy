"""Read-only post-test check. Never imported by the policy, search or reward."""

import json
import sys
from collections import Counter
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g54_choices import compare, events_after
from g55_bank import offset
from g57_context import GRAPH
from g86_eval import file, read, settings
from g86_play import TEST
from joyrm.settled30 import trace, window
from v8_collect import digest
from v9_data import decode
from v9_score import raw


def after(g, start, target):
    events = Counter()
    for i, b in g["bosses"].items():
        if int(i) < start:
            continue
        what = [e[3] for _, e in b["events"]]
        draws = sum(a[0] == "draw" and name(a[2]) == target for a in what)
        events.update(fights=1, drawn_fights=int(draws > 0))
        row = events_after(b, target)
        if row is not None:
            events.update(played_fights=1)
            events.update(row)
    return events


def receipts(g, start, target):
    """Expose delayed automatic play and distinguish generated vs ledger-paid block."""
    proofs = []
    for j in range(start, len(g["bosses"])):
        b = g["bosses"][str(j)]
        limit = window(b, True)
        events = dict(b["events"])
        for src, used, kind in trace(b, limit=limit)[1]:
            if kind != "marked" or name(events[src][3][2]) != target:
                continue
            turn = events[used][0]
            card = events[used][3]
            end = next(
                i
                for i in range(used + 1, len(events))
                if events[i][3][:2] == ["finish", card[1]]
            )
            incoming = [
                v[3][1]
                for i, v in events.items()
                if i > end and v[0] == turn and v[3][0] == "incoming"
            ]
            proofs.append(
                {
                    "act": b["act"],
                    "room": b["room"],
                    "installed": events[src][0],
                    "activated": turn,
                    "card": card[2],
                    "automatic": bool(card[3]),
                    "block_before": events[used][2],
                    "block_after": events[end][2],
                    "incoming": incoming,
                    "paid_block": sum(
                        n
                        for i, p, n in raw(b, limit, True)["ledger"]
                        if p == used and events[i][3][0] == "incoming"
                    ),
                    "cleared": bool(b["cleared"]),
                }
            )
    return proofs


def configure(key, _, hero, opening, audit):
    return settings(key, hero, opening, audit)


def main(k):
    if k not in ("full", "binary", "wide", "fight"):
        raise ValueError("unverified actor")
    rows = read(k)["Silent"]
    roles = json.loads(GRAPH.read_text())["roles"]
    target = "MASTER_PLANNER"
    ids = [vid for vid, (t, v) in vocab().items() if t == "card" and name(v) == target]
    cases = []
    for r in rows:
        for (_, f, offer, i, j), (at, cards, *_) in zip(
            r["picks"], r["context57"], strict=True
        ):
            if at != j:
                raise ValueError("unmatched decision")
            kind, vid = offer[i]
            if kind != 17 or name(vocab()[vid][1]) != target:
                continue
            cmd, env = settings(k, "Silent", r["opening"], False)
            env["SPIRE_TRAIL54"] = "1"
            playable = Counter()
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "plays.bin"
                cmd[5:7] = ["trace-cal", path]
                g = json.loads(execute(cmd, env).stdout)
                for row in decode(path):
                    if (
                        row["index"] <= j
                        or row["index"] >= g["end"]
                        or row["dtype"] != 1
                    ):
                        continue
                    hit = np.isin(row["cat"][row["cls_tok"], 17], ids) & np.isin(
                        row["cls_kind"], [1, 2]
                    )
                    if hit.any():
                        playable.update(legal=1, selected=int(hit[row["a"]]))
            if any(g[t] != r[t] for t in ("picks", "floor", "won")):
                raise ValueError("replay changed")
            _, _, first = compare(
                ("Silent", r, target, ids),
                configure=partial(configure, k),
                sampled=True,
            )
            cases.append(
                {
                    "floor": f,
                    "test_index": TEST.index(r["opening"]),
                    "receipts": receipts(g, offset(g, j, False), target),
                    "size": len(cards),
                    "end": g["floor"],
                    "sources": {
                        role: Counter(name(c) for c in cards if name(c) in roles[role])
                        for role in ("discard", "draw")
                    },
                    "opportunities": playable,
                    "first": first,
                    "events": after(g, offset(g, j, False), target),
                }
            )
    out = {
        "code": digest(Path(__file__)),
        "source": digest(file(k)),
        "graph": digest(GRAPH),
        "cases": cases,
    }
    Path(f"results/graph86-{k}-cases.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
