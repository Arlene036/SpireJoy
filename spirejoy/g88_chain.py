"""Secondary audit only. A refund can be useful even when energy wasn't zero."""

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
from g88_eval import file, read
from g88_play import settings
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def effects(battle):
    seq, plays = timeline(battle)
    events = dict(seq)
    sources = defaultdict(set)
    for p in plays.values():
        if p.auto and p.source in plays:
            for i, e in p.events["gain"]:
                before = events[i][1] - e[1]
                if before >= 0:
                    sources[p.i].add("empty" if not before else "positive")
    if not sources:
        return set()
    # Attribution is per play. Do not assign individual units in a mixed grant.
    tags = {i: next(iter(v)) if len(v) == 1 else "mixed" for i, v in sources.items()}
    signals = {key + "_refund" for key in tags.values()}
    spent = {}
    for p in plays.values():
        found = {tags[i] for i in p.funds if i in tags and p.turn == plays[i].turn}
        if not p.auto and found:
            spent[p.i] = found
            for key in found:
                signals.add(key + "_spent")
                if p.drawn():
                    signals.add(key + "_draw")
    if spent:
        for i, node, v in raw(battle, window(battle, True), True)["ledger"]:
            if v <= 0 or node not in spent:
                continue
            tag = events[i][3][0]
            if tag not in ("hit", "incoming"):
                raise ValueError("non-battle payout")
            for key in spent[node]:
                signals.update((key + "_paid", key + "_" + tag))
    return signals


def replay(job):
    k, r = job
    g = json.loads(execute(*settings(k, "Silent", r["opening"], False)).stdout)
    if any(g[t] != r[t] for t in ("won", "floor", "picks")):
        raise ValueError("different play")
    seen = set()
    counts = Counter()
    for b in g["bosses"].values():
        tags = effects(b)
        counts.update(tags)
        seen.update(tags)
    if "positive_paid" in seen and "empty_paid" not in seen:
        seen.add("additional_runs")
    return seen, counts


def main(k, n):
    rows = read(k)["Silent"]
    plays = Counter()
    fights = Counter()
    with ProcessPoolExecutor(n) as pool:
        for marks, c in pool.map(replay, [(k, r) for r in rows]):
            plays.update(marks)
            fights.update(c)
    out = {
        "source": digest(Path(__file__)),
        "records": digest(file(k)),
        "n": len(rows),
        "runs": plays,
        "battles": fights,
    }
    Path(f"results/graph88-{k}-refund.json").write_text(encode(out) + "\n")
    print(k, plays, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
