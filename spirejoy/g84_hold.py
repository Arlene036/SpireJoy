"""Cross-turn and same-turn energy evidence. Audit only, no card names."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

from g26_eval import encode
from g53_screen import execute
from g84_play import settings, stamp
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def carry(b):
    events = dict(b["events"])
    result = {}
    for (i, t, old), (j, u, new) in zip(b["zones"], b["zones"][1:], strict=False):
        if u != t + 1:
            continue
        ids = set(old[0]) & set(new[0])
        for n in range(i, j):
            a = events[n][3]
            if a[0] in {"play", "discard", "draw", "gen", "burn"}:
                ids.discard(a[1])
        if u in result:
            raise ValueError("ambiguous turn")
        result[u] = ids
    return result


def flags(b):
    _, plays = timeline(b)
    held = carry(b)
    seen = set()
    if held:
        seen.add("boundary")
    if any(held.values()):
        seen.add("held")
    funded = defaultdict(set)
    for p in plays.values():
        if p.auto and p.source in plays and p.seen("gain"):
            funded[p.source].add(p.i)
    if not funded:
        return seen
    used = {x for p in plays.values() if not p.auto for x in p.funds}
    settled = {j for _, j, x in raw(b, window(b, True), True)["ledger"] if x > 0}
    paid = {x for p in plays.values() if not p.auto and p.i in settled for x in p.funds}
    for src, targets in funded.items():
        turn = plays[src].turn
        if any(plays[t].turn != turn for t in targets):
            raise ValueError("inconsistent source")
        same = {t for t in targets if plays[t].uid in held.get(turn, set())}
        repeated = {t for t in same if plays[t].uid in held.get(turn - 1, set())}
        for prefix, group in [("", targets), ("held_", same), ("twice_", repeated)]:
            if group:
                seen.add(prefix + "refund")
                if len({plays[t].uid for t in group}) >= 2:
                    seen.add(prefix + "double")
                if group & used:
                    seen.add(prefix + "spent")
                if group & paid:
                    seen.add(prefix + "settled")
    return seen


def replay(job):
    k, r = job
    g = json.loads(execute(*settings(k, "Silent", r["opening"], False)).stdout)
    if any(r[x] != g[x] for x in ("won", "picks", "floor")):
        raise ValueError("path mismatch")
    marks = [flags(b) for b in g["bosses"].values()]
    return (
        Counter(set().union(*marks)),
        Counter(f for v in marks for f in v),
        len(marks),
    )


def main(k, n):
    from g84_eval import file, read

    totals, counts = Counter(), Counter()
    rows = read(k)["Silent"]
    fights = 0
    with ProcessPoolExecutor(n) as pool:
        for r, c, f in pool.map(replay, [(k, r) for r in rows]):
            totals.update(r)
            counts.update(c)
            fights += f
    result = {
        "data": digest(file(k)),
        "code": digest(Path(__file__)),
        "actor": stamp(k),
        "runs": len(rows),
        "fights": fights,
        "by_run": totals,
        "by_fight": counts,
    }
    Path(f"results/graph84-{k}-hold.json").write_text(encode(result) + "\n")
    print(k, totals)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
