"""Post-hoc score audit. No training, labels, threshold changes or wins inferred."""

import json
import zlib
from pathlib import Path
from statistics import fmean

import g133_play as play
from g26_eval import HEROES, encode
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest


def required(prefix, remaining, target=0.7):
    """At the observed fight count, mean score needed on remaining fights."""
    if remaining < 1 or not prefix or any(not 0 <= x <= 1.0000001 for x in prefix):
        raise ValueError("need an observed prefix and suffix")
    return (target * (len(prefix) + remaining) - sum(prefix)) / remaining


def analyze(r, battles):
    by_act = {a: [] for a in (1, 2, 3)}
    final = []
    for i in range(len(battles)):
        b = battles[str(i)]
        val = scalar(credit(b, limit=window(b, True))[0])
        by_act[b["act"]].append(val)
        if b["act"] == 3 and b["room"] == "boss":
            final.append(val)
    first, second, third = by_act.values()
    whole = fmean(first + second + third)
    if not first or not second or not third or abs(whole - r["complete_j"]) > 1e-8:
        raise ValueError("unreconciled score")
    need1 = required(first, len(second) + len(third))
    need2 = required(first + second, len(third))
    return {
        "opening": r["opening"],
        "won": int(r["won"]),
        "whole": whole,
        "battles": [len(x) for x in by_act.values()],
        "act1": fmean(first),
        "act2": fmean(second),
        "act3": fmean(third),
        "boss": final,
        "act3_minus_1": fmean(third) - fmean(first),
        "needed_after_1": need1,
        "needed_after_2": need2,
        "impossible_after_1": int(need1 > 1 + 1e-10),
        "impossible_after_2": int(need2 > 1 + 1e-10),
        "any_last_boss_high": int(any(s >= 0.7 for s in final)),
        "any_act3_high": int(max(third) >= 0.7),
        "act3_high": int(fmean(third) >= 0.7),
        "run_high": int(whole >= 0.7),
    }


def main():
    doc = {
        "dependencies": {
            str(k): digest(Path(k))
            for k in (
                "g133_late.py",
                "g133_play.py",
                "joyrm/settled30.py",
            )
        },
        "records": {},
    }
    for k in play.ARMS:
        doc["records"][k] = digest(play.file(k))
        group = {h: [] for h in HEROES}
        with play.file(k).open() as f:
            if json.loads(next(f)) != play.stamp(k):
                raise ValueError("different actor")
            seen = []
            for l in f:
                r = json.loads(l)
                h, s = r["hero"], r["opening"]
                seen.append((h, s))
                if not r["act2"]:
                    continue
                p = play.path(k, h, s)
                if digest(p) != r["event_hash"]:
                    raise ValueError("invalid trajectory")
                d = json.loads(zlib.decompress(p.read_bytes()))
                if not any(b["act"] == 3 for b in d["bosses"].values()):
                    continue
                group[h].append(analyze(r, d["bosses"]))
            if seen != [(h, s) for s in play.TEST for h in HEROES]:
                raise ValueError("incomplete cohort")
        doc[k] = group
        print(k, [len(group[h]) for h in HEROES], flush=True)
    Path("results/graph133-late.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
