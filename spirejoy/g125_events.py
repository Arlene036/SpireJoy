"""Read immutable battle logs. Never feed these evaluation measurements to the actor."""

import json
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

from g26_eval import HEROES, encode
from g65_panel import paired
from g91_receipts import loops
from g118_receipts import renewals
from g119_receipts import conversions
from g125_play import ARMS, BASE, PAIRS, TEST, file, path, read
from joyrm.realized import timeline
from joyrm.sequence125 import evaluate
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def measure(job):
    k, h, s, code, j, won = job
    src = path(k, h, s)
    if digest(src) != code:
        raise ValueError("changed event log")
    g = json.loads(zlib.decompress(src.read_bytes()))
    if g["won"] != won or g["retry"] or g["practice"] or g["restart62"]:
        raise ValueError("different trajectory")
    scores = evaluate(g["bosses"], g["won"])
    if abs(scores["J"] - j) > 1e-8:
        raise ValueError(("joy drift", scores["J"], j))
    totals = Counter({k: scores[k] for k in ("J", "T", "S")})
    totals.update(runs=1)
    for b in g["bosses"].values():
        totals.update(battles=1, victories=int(b["cleared"]))
        if h == "Ironclad":
            r = loops(b)
            totals.update(r)
            if b["room"] == "boss":
                totals.update({"boss_" + name: value for name, value in r.items()})
        elif any(e[0] == "discard" for _, (_, _, _, e) in b["events"]):
            flow = raw(b, window(b, True), True)
            q = renewals(b["events"], flow)
            totals.update(q)
            if q["paid118"]:
                totals.update(renewed_fights=1, renewed_clears=int(b["cleared"]))
            _, p = timeline(b)
            totals.update(conversions(p, b["events"], flow["ledger"]))
    totals.update(
        renewed_runs=int(totals["renewed_fights"] > 0),
        renewed_twice=int(totals["renewed_fights"] >= 2),
        recycled=int(totals["paid_any_redrawn"] > 0),
        small_loop=int(totals["paid_8_redrawn"] > 0),
        refund_hit_or_guard=int(totals["direct119"] > 0),
    )
    return [h, s, totals]


def origin(k):
    return {
        "records": digest(file(k)),
        "inputs": {
            f: digest(Path(f))
            for f in (
                "g125_events.py",
                "g125_play.py",
                "g91_receipts.py",
                "g85_proof.py",
                "g118_receipts.py",
                "g119_receipts.py",
                "joyrm/sequence125.py",
                "joyrm/settled30.py",
                "joyrm/realized.py",
                "g57_uid.py",
                "g16_overlap.py",
                "v9_score.py",
            )
        },
    }


def one(k, n):
    dst = BASE / f"{k}-battles.json"
    start = origin(k)
    if dst.exists() and json.loads(dst.read_text())["source"] == start:
        return
    rows = read(k)
    jobs = [
        (k, h, r["opening"], r["event_hash"], r["complete_j"], r["won"])
        for h, rs in rows.items()
        for r in rs
    ]
    with ProcessPoolExecutor(n) as pool:
        samples = list(pool.map(measure, jobs, chunksize=8))
    if start != origin(k):
        raise ValueError("input drift")
    dst.write_text(encode({"source": start, "samples": samples}))
    print(k, len(samples), "verified", flush=True)


def report():
    out = {"source": {}, "heroes": {}}
    d = {}
    for k in ARMS:
        x = json.loads((BASE / f"{k}-battles.json").read_text())
        out["source"][k] = origin(k)
        if x["source"] != out["source"][k] or [(h, s) for h, s, _ in x["samples"]] != [
            (h, s) for h in HEROES for s in TEST
        ]:
            raise ValueError(k)
        d[k] = {
            h: [Counter(m) for hero, _, m in x["samples"] if hero == h] for h in HEROES
        }
    for h in HEROES:
        totals = {}
        for k in ARMS:
            c = Counter()
            for row in d[k][h]:
                c.update(row)
            totals[k] = c
        axes = (
            ("S", "T", "J", "recycled", "small_loop")
            if h == "Ironclad"
            else ("S", "T", "J", "renewed_runs", "renewed_twice", "refund_hit_or_guard")
        )
        out["heroes"][h] = {
            "totals": totals,
            "paired": {
                a + "-" + b: {
                    name: paired(
                        [
                            x[name] - y[name]
                            for x, y in zip(d[a][h], d[b][h], strict=True)
                        ]
                    )
                    for name in axes
                }
                for a, b in PAIRS
            },
        }
    return out


if __name__ == "__main__":
    for k in sys.argv[2:] or ARMS:
        if k == "report":
            Path("results/graph125-events.json").write_text(encode(report()) + "\n")
        else:
            one(k, int(sys.argv[1]))
