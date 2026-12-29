"""Independent diagnostics on actual hands, payouts and deck compression."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g53_screen import execute
from g81_settlement import observe
from g83_diverge import summarize
from g84_hold import flags
from g85_proof import contexts, cycle
from g86_eval import file, read
from g86_play import settings, stamp
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def refund_flags(battle):
    """Trace zero-to-positive automatic refunds into paid actions and actual outcomes."""
    seq, plays = timeline(battle)
    events = dict(seq)
    refunds = {
        p.i
        for p in plays.values()
        if p.auto
        and p.source in plays
        and any(events[j][1] == e[1] for j, e in p.events["gain"])
    }
    if not refunds:
        return set()
    seen = {"empty_refund"}
    use = {p.i for p in plays.values() if not p.auto and p.funds & refunds}
    if not use:
        return seen
    seen.add("empty_spent")
    for i, node, amount in raw(battle, window(battle, True), True)["ledger"]:
        if node in use and amount > 0:
            tag = events[i][3][0]
            if tag not in ("hit", "incoming"):
                raise ValueError("unknown realized payout")
            seen.update(("empty_paid", "empty_" + tag))
    return seen


def one(job):
    k, r, keys = job
    h = r["hero"]
    g = json.loads(execute(*settings(k, h, r["opening"], False)).stdout)
    if any(g[t] != r[t] for t in ("won", "floor", "picks")):
        raise ValueError("failed replay")
    first = {}
    for (_, _, offer, idx, _), n in zip(g["picks"], g["completed"], strict=True):
        kind, cid = offer[idx]
        if kind == 17:
            first.setdefault(name(vocab()[cid][1]), n)
    matches = keys & first.keys()
    recorded = {
        t: Counter(runs=1, later=int(first[t] < len(g["bosses"]))) for t in matches
    }
    boss = Counter()
    marks = set()
    for j in range(len(g["bosses"])):
        b = g["bosses"][str(j)]
        if h == "Ironclad" and b["room"] == "boss":
            boss.update(cycle(b))
        if h == "Silent":
            marks.update(flags(b))
            marks.update(refund_flags(b))
        if not any(first[t] <= j for t in matches):
            continue
        tags = observe(b)
        for t in matches & tags.keys():
            if first[t] <= j:
                recorded[t].update(tags[t])
    for key, x in recorded.items():
        for metric, tag in (
            ("played", "play"),
            ("repeat", "repeat"),
            ("direct8", "contributed"),
        ):
            if bool(x[metric]) != (tag in r["usage"][key]):
                raise ValueError("inconsistent utilization evidence")
        x.update(
            used=int(bool(x["played"])),
            repeated=int(bool(x["repeat"])),
            triggered=int(bool(x["generated"] + x["marked"])),
            delayed=int(bool(x["ticks"])),
        )
    return h, recorded, boss, marks


def main(k, workers):
    panel = Path("results/graph15.json")
    keys = {h: set(x) for h, x in json.loads(panel.read_text())["community"].items()}
    games = read(k)
    records = {h: {t: Counter() for t in names} for h, names in keys.items()}
    bosses = Counter()
    paid = Counter()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(k, r, keys[h]) for h in HEROES for r in games[h]]
        for i, (h, rec, b, marks) in enumerate(pool.map(one, jobs), 1):
            for t, x in rec.items():
                records[h][t].update(x)
            bosses.update(b)
            paid.update(marks)
            if i % 500 == 0:
                print(k, i, flush=True)
    result = {
        "source": digest(Path(__file__)),
        "data": digest(file(k)),
        "actor": stamp(k),
        "bosses": bosses,
        "paid": paid,
        "usage": records,
        "contexts": {h: contexts(games[h]) for h in HEROES},
    }
    if k == "full":
        result["changes"] = {}
        for other, scale in (("off", 0), ("boost", 4)):
            right = read(other)
            result["changes"][other] = {
                h: summarize(zip(games[h], right[h], strict=True), scale, vocab())
                for h in HEROES
            }
    Path(f"results/graph86-{k}-proof.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
