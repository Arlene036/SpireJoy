"""Re-score the same suffix under both terminal functions, holding prefix and actor fixed."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import mean

if __name__ == "__main__":
    from g57_uid import install

    install()

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g110_deep import file, read
from g110_earlier import earlier
from g110_hold import points
from g111_bank import BASE, DIR, load, rank
from g111_play import CELLS, settings, stamp
from joyrm.earned111 import evaluate
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

REPS = 8
ACTORS = ("parent", *CELLS)
RESULT = Path("results/graph111-hold.json")


def jobs():
    anchors = []
    train = load()
    for h in HEROES:
        options = sorted(
            [x for x in train if x["hero"] == h],
            key=lambda r: rank(r["best"]),
            reverse=True,
        )
        solved = [x for x in options if x["best"]["won"]]
        for x in solved or options[:2]:
            for kind, cut, *_ in points(x["best"]):
                if kind in ("draft", "first"):
                    anchors.append((h, x["opening"], "train_" + kind, cut))
    for x in read(True):
        mark = earlier(x["best"])
        if mark:
            anchors.append((x["hero"], x["opening"], "held", mark[1]))
    return [(h, s, k, 111500000 + i, c) for h, s, k, c in anchors for i in range(REPS)]


def discounted(rows):
    """Offline tie check. No cut-off, no extra signal for unproductive fights."""
    groups = defaultdict(list)
    for act, win, j in rows:
        if act not in (1, 2, 3) or type(win) is not bool or not 0 <= j <= 1:
            raise ValueError("unverified fight")
        if win:
            groups[act].append(j)
    return (
        sum(
            0.25 * 0.75**i * j
            for a in groups.values()
            for i, j in enumerate(sorted(a, reverse=True))
        )
        / 3
    )


def trial(task):
    k, h, s, phase, stream, cut = task
    c, e = settings(k, h, s, False)
    e.update(SPIRE_STREAM=str(stream), SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(cut))
    g = json.loads(execute(c, e).stdout)
    if (
        g["trace54"][: len(cut)] != cut
        or g["restart62"] != len(cut)
        or g["practice"]
        or g["retry"]
        or len(g["trace54"]) != g["end"]
    ):
        raise ValueError("failed to recover state")
    start = offset(g, len(cut), phase != "train_draft")
    f = g["bosses"].get(str(start))
    scores = evaluate(g, full=True)
    return [
        h,
        s,
        phase,
        stream,
        len(cut),
        int(g["won"]),
        int(f["cleared"]) if f else None,
        scores["average"],
        scores["joy"],
        discounted(
            (b["act"], b["cleared"], scalar(credit(b, limit=window(b, True))[0]))
            for b in g["bosses"].values()
        ),
        int("cap" in g),
    ]


def summarize(records):
    # First average within one opening, then across distinct openings.
    slots = defaultdict(list)
    for _, s, _, _, _, win, clear, j, t, d, cap in records:
        if clear is not None and not cap:
            slots[s].append((win, clear, j, t, d))
    results = Counter(
        attempts=len(records),
        starts=len(slots),
        valid=sum(map(len, slots.values())),
        wins=sum(a[5] for a in records),
        clears=sum(a[6] or 0 for a in records),
    )
    contrasts = []
    for rows in slots.values():
        pairs = []
        for a, b in combinations(rows, 2):
            if a[1] == b[1]:
                continue
            w, l = (a, b) if a[1] else (b, a)
            if l[0]:
                raise ValueError("won after a lost battle")
            gaps = [(w[i] + w[0] - l[i] - l[0]) / 2 for i in (2, 3, 4)]
            pairs.append(
                [x for v in gaps for x in (v, int(v < -1e-7), int(abs(v) <= 1e-7))]
            )
        if pairs:
            contrasts.append([mean(x) for x in zip(*pairs, strict=True)])
            results["pairs"] += len(pairs)
    keys = [
        "mean_gap",
        "mean_reversed",
        "mean_tie",
        "earned_gap",
        "earned_reversed",
        "earned_tie",
        "discounted_gap",
        "discounted_reversed",
        "discounted_tie",
    ]
    return dict(
        results,
        eligible=len(contrasts),
        values={
            k: mean(r[j] for r in contrasts) if contrasts else None
            for j, k in enumerate(keys)
        },
    )


def report(workers=None, actors=ACTORS):
    panel = jobs()
    out = {}
    for k in actors:
        p = BASE / f"repeat-{k}.json"
        sig = {
            "actor": stamp(k),
            "held": digest(file(True)),
            "bank": digest(DIR / "index.json"),
            "sources": {
                str(p): digest(Path(p))
                for p in (
                    Path(__file__),
                    "g110_hold.py",
                    "g110_earlier.py",
                    "g55_bank.py",
                    "joyrm/earned111.py",
                )
            },
        }
        if not p.exists() and workers:
            with ThreadPoolExecutor(workers) as pool:
                data = list(pool.map(trial, [(k, *a) for a in panel]))
            p.write_text(encode([sig, data]))
        signature, rows = json.loads(p.read_text())
        if sig != signature or any(
            r[:5] != [*j[:-1], len(j[-1])] for j, r in zip(panel, rows, strict=True)
        ):
            raise ValueError("stale replays")
        out[k] = {"file": digest(p), "inputs": sig}
        for h in HEROES:
            out[k][h] = {
                kind: summarize([r for r in rows if r[0] == h and r[2] == kind])
                for kind in ("held", "train_first", "train_draft")
            }
        if workers:
            print(k, len(rows), flush=True)
    return out


if __name__ == "__main__":
    ans = report(int(sys.argv[1]), sys.argv[2:] or ACTORS)
    if not sys.argv[2:]:
        RESULT.write_text(encode(ans) + "\n")
