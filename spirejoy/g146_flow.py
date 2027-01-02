"""Evaluation only. Trace one paid follow-up and an extra draw to the same result."""

import json
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import g146_play as play
from g26_eval import encode
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def scan(events, plays, ledger):
    """Edges stay inside the player turn. Attribute an outcome to a single turn."""
    paths = {}
    turns = defaultdict(set)
    for i, p in plays.items():
        t = p.turn
        if t <= 0:
            continue
        flags = set()
        for a in ledger["parents"][i]:
            if a >= i:
                raise ValueError("back edge")
            if a in plays and plays[a].turn == t:
                flags.update(paths[a])
        arrival = ledger["arrivals"][i]
        if arrival and arrival[:2] == (t, "extra"):
            flags.add("draw")
        if p.seen("gain"):
            turns["gain"].add(t)
        if p.auto and p.source is not None and p.seen("gain"):
            turns["refund"].add(t)
        if not p.auto:
            for a in p.funds:
                if (
                    a not in plays
                    or a not in ledger["parents"][i]
                    or plays[a].turn != t
                    or not plays[a].seen("gain")
                ):
                    continue
                flags.add("spent")
                if plays[a].auto and plays[a].source is not None:
                    flags.add("discard_spent")
        paths[i] = flags
        if "spent" in flags:
            turns["spent"].add(t)
    for j, i, value in ledger["ledger"]:
        if value <= 0 or i not in paths:
            continue
        t = plays[i].turn
        f = paths[i]
        if events[j][1][0] != t:
            continue
        kind = {"hit": "damage", "incoming": "guard"}[events[j][1][3][0]]
        if "draw" in f:
            turns["draw_paid"].add(t)
        if "spent" in f:
            turns["energy_paid"].add(t)
        if {"draw", "spent"} <= f:
            turns["same"].add(t)
            turns[kind].add(t)
            if "discard_spent" in f:
                turns["strict"].add(t)
    turns["coincide"] = turns["energy_paid"] & turns["draw_paid"]
    if (
        not turns["strict"]
        <= turns["same"]
        <= turns["coincide"]
        <= turns["spent"]
        <= turns["gain"]
    ):
        raise ValueError("inconsistent linkage")
    return {k: sorted(v) for k, v in turns.items() if v}


def measure(b):
    if not any(a[0] == "gain" and a[1] > 0 for _, (_, _, _, a) in b["events"]):
        return {}
    e, p = timeline(b)
    return scan(e, p, raw(b, window(b, True), True))


def actor(key):
    counts = {}
    for hero, rows in play.read(key).items():
        c = Counter()
        examples = []
        for r in rows:
            path = play.path(key, hero, r["opening"])
            if digest(path) != r["event_hash"]:
                raise ValueError("event mismatch")
            stats = Counter()
            for j, b in json.loads(zlib.decompress(path.read_bytes()))[
                "bosses"
            ].items():
                d = measure(b)
                for tag, v in d.items():
                    stats[tag] += len(v)
                if d.get("same"):
                    stats["fights"] += 1
                    stats["clears"] += int(b["cleared"])
                    stats["boss"] += int(b["room"] == "boss")
                if d.get("strict") and len(examples) < 5:
                    examples.append([r["opening"], j, b["room"], b["cleared"], d])
            c.update(stats)
            c.update({k + "_runs": 1 for k, v in stats.items() if v > 0})
            c.update(
                starts=1,
                multiple=int(stats["same"] >= 2),
                two_clears=int(stats["clears"] >= 2),
            )
        counts[hero] = {"counts": c, "proof": examples}
        print(key, hero, c["same_runs"], c["strict_runs"], flush=True)
    return counts


def main():
    out = {}
    for k in (
        "parent",
        "joint",
        "cover",
        "weight",
        "binary",
        "practice",
        "input",
        "bare",
    ):
        for _ in range(240):
            if play.file(k).is_file():
                break
            time.sleep(4)
        out[k] = actor(k)
    deps = [
        "g146_flow.py",
        "g146_play.py",
        "v9_score.py",
        "joyrm/settled30.py",
        "joyrm/realized.py",
        *(play.file(k) for k in out),
    ]
    Path("results/graph146-flow.json").write_text(
        encode({"groups": out, "source": {str(p): digest(Path(p)) for p in deps}})
        + "\n"
    )


if __name__ == "__main__":
    main()
