"""Does a high-scoring battle survive aggregation? No updates or threshold changes."""

import json
import sys
import zlib
from collections import Counter
from pathlib import Path
from statistics import fmean

import g129_play as play
from g26_eval import HEROES, encode
from g129_bridge import receipt
from joyrm.settled30 import WEIGHTS, credit, scalar, window
from v8_collect import digest


def summarize(rows):
    if not rows:
        raise ValueError("missing battles")
    scores = [scalar(r) for _, r in rows]
    j = fmean(scores)
    peaks = sum(v >= 0.70 for v in scores)
    result = Counter(
        runs=1,
        fights=len(rows),
        high_battles=peaks,
        any_high=int(peaks > 0),
        several_high=int(peaks >= 2),
        high_runs=int(j >= 0.70),
        J=j,
        peak=max(scores),
        boss_high=sum(b and x >= 0.70 for (b, _), x in zip(rows, scores, strict=True)),
        bosses=sum(b for b, _ in rows),
    )
    for k, w in WEIGHTS.items():
        v = fmean(r[k] for _, r in rows)
        result[k] = v
        result[k + "_zero"] = int(v == 0)
        result[k + "_upper"] = int(j + w * (1 - v) >= 0.70)
    return result


def run(key):
    res = play.read(key)
    out = {"records": digest(play.file(key))}
    for h in HEROES:
        totals = Counter()
        bridge = Counter()
        for r in res[h]:
            p = play.path(key, h, r["opening"])
            if digest(p) != r["event_hash"]:
                raise ValueError("event change")
            d = json.loads(zlib.decompress(p.read_bytes()))
            values = [
                (b["room"] == "boss", credit(b, limit=window(b, True))[0])
                for b in d["bosses"].values()
            ]
            stats = summarize(values)
            if abs(stats["J"] - r["complete_j"]) > 1e-8:
                raise ValueError("different run score")
            totals.update(stats)
            local = Counter()
            for fight in d["bosses"].values():
                local.update(receipt(fight))
            bridge.update(local)
            bridge.update({key + "_runs": int(n > 0) for key, n in local.items()})
        out[h] = dict(totals) | {"bridge": bridge}
    return out


def source():
    return {
        k: digest(Path(k))
        for k in (
            "g129_scale.py",
            "g129_bridge.py",
            "g129_play.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
            "v9_score.py",
        )
    }


def main():
    for k in sys.argv[1:]:
        if k == "report":
            out = {"source": source()}
            for actor in ("parent", *play.TRAINED):
                r = json.loads((play.BASE / (actor + "-scale.json")).read_text())
                if r["source"] != source() or r["body"]["records"] != digest(
                    play.file(actor)
                ):
                    raise ValueError("stale scale diagnostic")
                out[actor] = r["body"]
            Path("results/graph129-scale.json").write_text(encode(out) + "\n")
        else:
            p = play.BASE / (k + "-scale.json")
            p.write_text(encode({"source": source(), "body": run(k)}))
            print(k, flush=True)


if __name__ == "__main__":
    main()
