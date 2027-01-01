"""Check which observed mechanics can influence the terminal within-tier contrast."""

import json
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    from g57_uid import install

    install()

from g26_eval import HEROES, encode
from g65_panel import paired
from g91_receipts import loops
from g118_receipts import renewals
from g119_receipts import conversions
from g125_collect import MARK, REPS, verified
from joyrm.realized import timeline
from joyrm.sequence125 import settle
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_score import raw

OUT = Path("results/graph125-coverage.json")
KEYS = {
    "Ironclad": ("paid_any_redrawn", "paid_8_redrawn"),
    "Silent": ("paid118", "direct119"),
}


def mechanics(hero, b):
    if hero == "Ironclad":
        return loops(b)
    if not any(e[0] == "discard" for _, (_, _, _, e) in b["events"]):
        return Counter()
    flow = raw(b, window(b, True), True)
    q = renewals(b["events"], flow)
    _, plays = timeline(b)
    q.update(conversions(plays, b["events"], flow["ledger"]))
    return q


def attribution(rows, won, i):
    """Hold the trajectory fixed. This deletes a fight score, not a game component."""
    before = settle(rows, won)
    after = rows.copy()
    a, r, c, _ = after[i]
    after[i] = (a, r, c, 0.0)
    gap = before["T"] - settle(after, won)["T"]
    if gap < -1e-9:
        raise ValueError("nonmonotone terminal bonus")
    return gap


def summarize(h, x):
    battles = [x["events"][str(i)] for i in range(len(x["events"]))]
    rows = [
        (b["act"], b["room"], b["cleared"], scalar(credit(b, limit=window(b, True))[0]))
        for b in battles
    ]
    effects = [mechanics(h, b) for b in battles]
    score = settle(rows, x["won"])
    features = {}
    for key in KEYS[h]:
        found = [i for i, m in enumerate(effects) if m[key] > 0]
        hits = [i for i in found if rows[i][2]]
        paid = [i for i in hits if attribution(rows, x["won"], i) > 1e-10]
        features[key] = Counter(
            fights=len(found),
            cleared=len(hits),
            influential=len(paid),
            runs=int(bool(found)),
            paid_runs=int(bool(paid)),
        )
    return score, features


def report():
    counts = {h: {k: Counter() for k in keys} for h, keys in KEYS.items()}
    gaps = {h: {k: [] for k in keys} for h, keys in KEYS.items()}
    totals = {h: Counter() for h in HEROES}
    for (h, _), group in groupby(verified(), key=lambda t: t[0][:2]):
        siblings = [summarize(h, x) for _, x in group]
        if len(siblings) != REPS:
            raise ValueError("incomplete opening")
        for key in KEYS[h]:
            diff = []
            for i, (s, m) in enumerate(siblings):
                peers = [
                    (p, t)
                    for j, (p, t) in enumerate(siblings)
                    if j != i and p["progress"] == s["progress"]
                ]
                stats = m[key]
                counts[h][key].update(stats)
                if not peers:
                    continue
                counts[h][key].update(
                    with_peer=stats["influential"], paired_runs=stats["paid_runs"]
                )
                alt = [p["T"] for p, t in peers if not t[key]["runs"]]
                if stats["runs"] and alt:
                    diff.append(s["T"] - fmean(alt))
            if diff:
                gaps[h][key].append(fmean(diff))
        totals[h].update(T=sum(s["T"] for s, _ in siblings), runs=len(siblings))
    sig = json.loads(Path("results/graph125-signal.json").read_text())
    for h, v in totals.items():
        if (
            v["runs"] != sig["groups"][h]["runs"]
            or abs(v["T"] / v["runs"] - sig["groups"][h]["T"]) > 1e-9
        ):
            raise ValueError("training rewards changed")
    return {
        "totals": counts,
        "contrasts": {
            h: {
                k: {"n": len(x), "difference": paired(x) if x else None}
                for k, x in items.items()
            }
            for h, items in gaps.items()
        },
        "source": {
            str(p): digest(p)
            for p in (
                MARK,
                Path("g125_coverage.py"),
                Path("results/graph125-signal.json"),
                Path("g91_receipts.py"),
                Path("g119_receipts.py"),
                Path("g118_receipts.py"),
            )
        },
    }


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
