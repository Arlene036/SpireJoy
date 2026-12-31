"""Independent replays. Separate visible hand renewal from reuse in a productive play."""

import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g111_receipts as audit
from g26_eval import encode
from g56_policy import offset
from g108_receipts import audit_totals
from g111_receipts import one as replay
from g117_receipts import observe as original
from g118_play import file, read, settings, stamp
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def renewals(events, graph):
    """Same turn only. Track actual draws by instance and filter automatic plays."""
    turns = defaultdict(list)
    for i, (t, _, _, e) in events:
        if t > 0:
            turns[t].append((i, e))
    ancestry = defaultdict(set)
    for i, n, paid in graph["ledger"]:
        t, _, _, e = events[i][1]
        if e[0] != "hit" or paid <= 0 or n is None:
            continue
        stack = [n]
        while stack:
            k = stack.pop()
            if k not in ancestry[t] and events[k][1][0] == t:
                ancestry[t].add(k)
                stack.extend(graph["parents"][k])
    out = Counter()
    for t, seq in turns.items():
        discarded = False
        draws = 0
        hand = set()
        used = set()
        hits = set()
        for i, e in seq:
            op = e[0]
            if op == "discard":
                discarded = True
            if op in ("burn", "discard", "gen", "draw"):
                hand.discard(e[1])
            if op == "draw" and not e[3] and discarded:
                hand.add(e[1])
                draws += 1
            if op == "play":
                if not e[3] and e[1] in hand:
                    used.add(e[1])
                    if i in ancestry[t]:
                        hits.add(e[1])
                hand.discard(e[1])
        if discarded:
            out.update(
                discard118=1,
                refill118=int(draws >= 2),
                used118=int(draws >= 2 and bool(used)),
                paid118=int(draws >= 2 and bool(hits)),
                multi118=int(draws >= 2 and len(hits) >= 2),
            )
    return out


def observe(g):
    data, c = original(g)
    victories = 0
    any_link = 0
    for b in g["bosses"].values():
        if not any(e[0] == "discard" for _, (_, _, _, e) in b["events"]):
            continue
        q = renewals(b["events"], raw(b, window(b, True), True))
        c.update(q)
        if q["paid118"]:
            any_link += 1
            victories += int(b["cleared"])
    c.update(
        renewed_fights=any_link,
        renewed_runs=int(any_link > 0),
        renewed_twice=int(any_link >= 2),
        renewed_clears=victories,
    )
    return data, c


def finalize(k, result):
    audit_totals(result["strikes"])
    for f in (
        "g118_receipts.py",
        "g56_policy.py",
        "g117_receipts.py",
        "g116_receipts.py",
        "g114_receipts.py",
        "joyrm/late115.py",
    ):
        result["dependencies"][f] = digest(Path(f))
    Path(f"results/graph118-{k}-receipts.json").write_text(encode(result) + "\n")


def cold_offset(scores):
    # trace-cal stores (raw + search offset) / T. Subtract offset / T
    # to recover bare logits at the same temperature before softmax.
    return offset(scores) / 0.30


def one(job):
    actor, row, _ = job
    _, env = settings(actor, row["hero"], row["opening"], False)
    if env["SPIRE_FAMILIES60"] != "0.30,1,1":
        raise ValueError("mismatched combat temperature")
    with patch.object(audit.cases.tracker, "offset", cold_offset):
        return replay(job)


def binding():
    return patch.multiple(
        audit,
        observe=observe,
        one=one,
        file=file,
        read=read,
        settings=settings,
        stamp=stamp,
        finalize=finalize,
    )


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for k in sys.argv[2:]:
            audit.report(k, int(sys.argv[1]))
