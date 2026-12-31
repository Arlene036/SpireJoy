"""Replay natural decisions. Audit compression, payment, and whether terminal averages reward losing a fight."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g94_cases as cases
from g26_eval import encode
from g29_usage import name, vocab
from g104_cases import observe as original
from g108_receipts import audit_totals, axes
from g109_eval import file, read
from g109_play import settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_score import raw


def carried(b):
    """An instance at both turn boundaries with no intervening redraw or play."""
    seen = Counter()
    events = b["events"]
    if not b.get("zones"):
        return Counter(missing_snapshots=1)
    pairs = []
    for (j, t, z), (k, u, v) in zip(b["zones"], b["zones"][1:], strict=False):
        if u != t + 1:
            continue
        seen["boundaries"] += 1
        moved = {
            a[1]
            for _, (_, _, _, a) in events[j:k]
            if a[0] in ("play", "draw", "discard", "burn")
        }
        candidates = set(z[0]).intersection(v[0]) - moved
        if candidates:
            pairs.append((k, u, candidates))
    if pairs:
        ledger = raw(b, window(b, True), True)["ledger"]
        paid = {n for _, n, amt in ledger if amt > 0}
        for start, u, candidates in pairs:
            seen["carry_boundary"] += 1
            seen["carry_cards"] += len(candidates)
            for i, (turn, _, _, a) in events[start:]:
                if turn > u:
                    break
                if (
                    a[0] not in ("draw", "discard", "burn", "play")
                    or a[1] not in candidates
                ):
                    continue
                candidates.remove(a[1])
                if a[0] == "play" and not a[3] and turn == u:
                    seen["carry_used"] += 1
                    seen["carry_paid"] += int(i in paid)
    return seen


def stages(bs):
    """Track availability explicitly. Late measures condition on reaching three battles."""
    out = Counter()
    for b in bs:
        out.update(carried(b))
        if b["act"] == 1:
            out["first_battles"] += 1
            out["first_cleared"] += int(b["cleared"])
    for stage, group in [
        ("early", bs[:3]),
        ("late", [b for b in bs if b["act"] >= 2][:3]),
    ]:
        if len(group) != 3:
            continue
        scores = [credit(b, limit=window(b, True))[0] for b in group]
        won = [int(b["cleared"]) for b in group]
        out[stage + "_n"] += 1
        out[stage + "_cleared"] += int(all(won))
        out[stage + "_mean"] += sum(map(scalar, scores)) / 3
        for axis in ("chain", "reuse", "flow"):
            out[stage + "_repeat_" + axis] += int(
                sum(int(a[axis] > 0) * w for w, a in zip(won, scores, strict=True)) >= 2
            )
        out[stage + "_double_high"] += int(
            sum(int(scalar(a) >= 0.70) * w for w, a in zip(won, scores, strict=True))
            >= 2
        )
        if stage == "late":
            early = [scalar(credit(b, limit=window(b, True))[0]) for b in bs[:3]]
            if len(early) == 3 and all(b["act"] == 1 for b in bs[:3]):
                out["paired_n"] += 1
                out["paired_change"] += (sum(map(scalar, scores)) - sum(early)) / 3
    return out


def observe(g):
    out = original(g)
    bs = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    out.update(stages(bs))
    total = 0.0
    for i, b in enumerate(bs):
        a = credit(b, limit=window(b, True))[0]
        z = axes(a, b["cleared"])
        if b["room"] == "boss":
            # g102_cases already recorded the high-score indicator.
            out.update({"boss_" + k: v for k, v in z.items() if k != "high"})
        out.update({"all_" + k: v for k, v in z.items()})
        j = scalar(a)
        if not b["cleared"] and i:
            delta = (j - total / i) / (i + 1)
            out.update(
                terminal=1,
                increase=int(delta > 1e-8),
                decrease=int(delta < -1e-8),
                shift=delta,
            )
        total += j
    return out


def one(job):
    with patch.multiple(cases, settings=settings, observe=observe):
        return cases.one(job)


def finalize(k, result):
    audit_totals(result["strikes"])
    Path(f"results/graph109-{k}-receipts.json").write_text(encode(result) + "\n")


def report(k, n):
    src = Path("results/graph15.json")
    names = json.loads(src.read_text())["community"]
    games = read(k)
    records = {h: {t: Counter() for t in names[h]} for h in games}
    strikes = {h: Counter() for h in games}
    shops = {h: Counter() for h in games}
    bosses, chain = Counter(), Counter()
    jobs = []
    for h, rows in games.items():
        idx = {
            i: name(t)
            for i, (kind, t) in vocab().items()
            if kind == "card" and name(t) in names[h]
        }
        jobs.extend((k, r, idx) for r in rows)
    with ProcessPoolExecutor(n) as pool:
        for j, (h, c, b, y, burst, store) in enumerate(pool.map(one, jobs), 1):
            if h != jobs[j - 1][1]["hero"]:
                raise ValueError("changed order")
            for t, val in c.items():
                records[h][t].update(val)
            bosses.update(b)
            chain.update(y)
            strikes[h].update(burst)
            shops[h].update(store)
            if j % 500 == 0:
                print(k, j, flush=True)
    result = {
        "source": digest(Path(__file__)),
        "actor": stamp(k),
        "data": digest(file(k)),
        "heroes": records,
        "dependencies": {
            str(p): digest(Path(p))
            for p in (
                src,
                "g108_receipts.py",
                "g104_cases.py",
                "g103_cases.py",
                "g102_cases.py",
                "g101_cases.py",
                "g94_cases.py",
                "g91_receipts.py",
                "joyrm/settled30.py",
                "joyrm/realized.py",
                "v9_score.py",
            )
        },
        "bosses": bosses,
        "refunds": chain,
        "strikes": strikes,
        "shops": shops,
    }
    finalize(k, result)


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]))
