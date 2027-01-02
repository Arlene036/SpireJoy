"""Post hoc, never called by training. Match each marked auto-play and use all draft options."""

import json
import zlib
from collections import Counter
from pathlib import Path

import g144_play as play
from g26_eval import encode
from g53_screen import execute
from g55_bank import offset
from g129_startup import observe
from joyrm.post127 import evaluate
from joyrm.realized import timeline
from joyrm.settled30 import trace, window
from v8_collect import digest
from v9_score import raw

STARTUP = Path("results/graph144-startup.json")
STREAMS = range(144992000, 144992024)


def receipts(b):
    seq, actions = timeline(b)
    w = window(b, True)
    path = raw(b, w, True)
    for origin, at, mode in trace(b, limit=w)[1]:
        if mode != "marked":
            continue
        auto = actions[at]
        discard = max(
            i
            for i, (_, _, _, e) in seq
            if origin < i < at and e[:2] == ["discard", auto.uid]
        )
        earlier = [
            p.turn
            for i, p in actions.items()
            if i < discard and p.uid == auto.uid and not p.auto
        ]
        source = max(
            (i for i, p in actions.items() if i < discard < p.end), default=None
        )
        if not auto.auto or not earlier or auto.uid not in b["observed"][discard][1]:
            raise ValueError("no marked instance")
        observed = [(seq[i][1][3][0], n) for i, node, n in path["ledger"] if node == at]
        yield {
            "instance": auto.uid,
            "earlier": earlier,
            "turn": auto.turn,
            "discard": discard,
            "auto": at,
            "card": seq[at][1][3][2],
            "by": seq[source][1][3][2] if source is not None else None,
            "block": sum(a[1] for _, a in auto.events["block"]),
            "ledger": observed,
        }


def run(row):
    s = row["opening"]
    path = play.path("joint", "Silent", s)
    base = json.loads(zlib.decompress(path.read_bytes()))
    c, e = play.settings("joint", "Silent", s, False)
    replay = json.loads(execute(c, dict(e, SPIRE_TRAIL54="1")).stdout)
    if replay["bosses"] != base["bosses"] or replay["picks"] != base["picks"]:
        raise ValueError("base trace")
    base = replay
    battles = base["bosses"]
    records = [dict(fight=i, **r) for i, b in battles.items() for r in receipts(b)]
    if len(records) != sum(x["including_unlinked"]["marked_auto"] for x in row["uses"]):
        raise ValueError("unmatched trigger")
    act, _, opts, chosen, j = next(p for p in base["picks"] if p[1] == row["at"])
    idx = offset(base, j, False)
    n = len(opts)
    if n != len(row["options"]) or base["trace54"][j] != [10, chosen, n]:
        raise ValueError("bad draft")
    c, e = play.settings("joint", "Silent", s, False)
    cells = []
    for a in range(n):
        prefix = base["trace54"][:j] + [[10, a, n]]
        sums = Counter()
        for stream in STREAMS:
            params = dict(
                e,
                SPIRE_STREAM=str(stream),
                SPIRE_SAMPLE122=str(stream * 1000000007 + s),
                SPIRE_TRAIL54="1",
                SPIRE_PREFIX62=encode(prefix),
            )
            g = json.loads(execute(c, params).stdout)
            if (
                g["trace54"][: j + 1] != prefix
                or g["restart62"] != j + 1
                or any(g["bosses"][str(i)] != battles[str(i)] for i in range(idx))
                or "cap" in g
                or g["retry"]
                or g["practice"]
            ):
                raise ValueError("replay drift")
            v = evaluate(g["bosses"], idx, g["won"], act)
            fights = [
                observe(g["bosses"][str(i)]) for i in range(idx, len(g["bosses"]))
            ]
            sums.update(
                n=1,
                clear=v[0],
                three=v[1],
                advance=v[7],
                won=v[6],
                install=int(any(x["installed"] for x in fights)),
                auto=int(any(x["marked_auto"] for x in fights)),
                double=int(any(x["marked_auto"] >= 2 for x in fights)),
                linked_win=int(any(x["marked_auto"] and x["cleared"] for x in fights)),
            )
        cells.append(sums)
        print(s, a, sums, flush=True)
    return {
        "opening": s,
        "idx": idx,
        "taken": chosen,
        "options": row["options"],
        "forks": cells,
        "receipts": records,
        "event_hash": digest(path),
    }


if __name__ == "__main__":
    rows = json.loads(STARTUP.read_text())["runs"]
    sources = (
        STARTUP,
        "g144_receipt.py",
        "g144_play.py",
        "g129_startup.py",
        "g55_bank.py",
        "joyrm/realized.py",
        "joyrm/settled30.py",
        "joyrm/post127.py",
        "v9_score.py",
    )
    out = {
        "streams": list(STREAMS),
        "actors": {"joint": play.stamp("joint")},
        "source": {str(p): digest(Path(p)) for p in sources},
        "rows": [run(r) for r in rows],
    }
    Path("results/graph144-receipt.json").write_text(encode(out) + "\n")
