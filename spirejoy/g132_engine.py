"""Follow naturally acquired starter effects in the held cohort, strictly after evaluation."""

import json
import zlib
from collections import Counter
from pathlib import Path

import g132_play as play
from g26_eval import encode
from g29_usage import name, vocab
from g129_startup import CARD, observe
from v8_collect import digest


def inspect(k):
    counts = Counter()
    ids = vocab()
    for r in play.read(k)["Silent"]:
        if CARD not in r["usage"]:
            continue
        p = play.path(k, "Silent", r["opening"])
        if digest(p) != r["event_hash"]:
            raise ValueError("invalid held evidence")
        game = json.loads(zlib.decompress(p.read_bytes()))
        j = min(
            i
            for _, _, opts, a, i in r["picks"]
            if opts[a][0] == 17 and name(ids[opts[a][1]][1]) == CARD
        )
        used = []
        for b in game["bosses"].values():
            if any(e[0] == "play" and e[2] == CARD for _, (_, _, _, e) in b["events"]):
                used.append(observe(b))
        counts.update(
            acquired=1,
            later_menus=sum(i > j for _, _, _, _, i in r["picks"]),
            used=int(bool(used)),
            observed_mark=int(any(v["marks"] for v in used)),
            observed_discard=int(any(v["later_discard"] for v in used)),
            linked=int(any(v["marked_auto"] for v in used)),
            linked_twice=int(any(v["marked_auto"] >= 2 for v in used)),
            linked_win=int(any(v["marked_auto"] and v["cleared"] for v in used)),
            used_battles=len(used),
            auto_events=sum(v["marked_auto"] for v in used),
        )
    return counts


def main():
    ref = Path("results/graph132-opportunity.json")
    opp = json.loads(ref.read_text())
    doc = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                ref,
                "g132_engine.py",
                "g129_startup.py",
                "joyrm/settled30.py",
                "g132_play.py",
            )
        }
    }
    for k in play.NORMAL:
        v = inspect(k)
        if k in opp:
            x = opp[k]["data"][CARD]
            if v["acquired"] != x.get("picked", 0) or v["used"] != x.get("played", 0):
                raise ValueError("different play events")
        doc[k] = v
        print(k, v, flush=True)
    Path("results/graph132-engine.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
