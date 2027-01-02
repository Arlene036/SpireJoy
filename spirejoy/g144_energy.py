"""After fitting, audit witnessed paths from card-funded plays to damage and absorbed block."""

import json
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import g144_play as play
from g26_eval import encode
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def audit(b):
    seq, actions = timeline(b)
    path = raw(b, window(b, True), True)
    issued = {i for i, p in actions.items() if p.seen("gain")}
    spent = {
        i
        for i, p in actions.items()
        if not p.auto
        and any(k in issued and p.turn == actions[k].turn for k in p.funds)
    }
    settled = defaultdict(set)
    immediate = defaultdict(set)
    for j, i, n in path["ledger"]:
        if n <= 0:
            continue
        mode = {"hit": "hit", "incoming": "guard"}[seq[j][1][3][0]]
        immediate[mode].add(i)
        pending = [i]
        while pending:
            x = pending.pop()
            if x in settled[mode]:
                continue
            settled[mode].add(x)
            pending.extend(path["parents"][x])
    hit = spent & immediate["hit"]
    guard = spent & immediate["guard"]
    paid = spent & (settled["hit"] | settled["guard"])
    chains = {i for i in spent if actions[i].drawn() and i in paid}
    if not (hit | guard) <= paid or (spent and not issued):
        raise ValueError("broken resource ancestry")
    return Counter(
        fights=1,
        gain=int(bool(issued)),
        spend=int(bool(spent)),
        direct=int(bool(hit)),
        blocked=int(bool(guard)),
        realized=int(bool(paid)),
        missed=int(bool(paid) and not hit),
        missed_clear=int(bool(paid) and not hit and b["cleared"]),
        draw=int(bool(chains)),
        no_receipt=int(bool(spent) and not paid),
    )


def main():
    src = {
        k: digest(Path(k))
        for k in (
            "g144_energy.py",
            "joyrm/realized.py",
            "joyrm/settled30.py",
            "v9_score.py",
            "g144_play.py",
        )
    }
    data = {}
    for k in ("parent", "joint", "wide", "weak"):
        src[str(play.file(k))] = digest(play.file(k))
        for h, rows in play.read(k).items():
            c = Counter()
            for x in rows:
                p = play.path(k, h, x["opening"])
                if digest(p) != x["event_hash"]:
                    raise ValueError("event drift")
                for b in json.loads(zlib.decompress(p.read_bytes()))["bosses"].values():
                    if b["room"] == "boss":
                        c.update(audit(b))
            if (
                c["realized"] != c["direct"] + c["missed"]
                or c["spend"] != c["realized"] + c["no_receipt"]
            ):
                raise ValueError("coverage")
            data[h + "/" + k] = c
            print(h, k, c, flush=True)
    Path("results/graph144-energy.json").write_text(
        encode({"source": src, "groups": data}) + "\n"
    )


if __name__ == "__main__":
    main()
