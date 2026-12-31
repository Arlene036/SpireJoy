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
from g118_receipts import observe as original
from g118_receipts import renewals
from g119_play import file, read, settings, stamp
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def conversions(plays, events, ledger):
    """Directly paid manual actions only. One observation per refund turn."""
    turns = defaultdict(set)
    for i, p in plays.items():
        if (
            p.auto
            and p.source in plays
            and plays[p.source].turn == p.turn
            and p.seen("gain")
        ):
            turns[p.turn].add(i)
    sinks = defaultdict(set)
    for i, j, amt in ledger:
        if amt > 0 and j is not None:
            sinks[j].add(events[i][1][3][0])
    counts = Counter()
    for t, src in turns.items():
        used = [
            x for x in plays.values() if not x.auto and x.turn == t and x.funds & src
        ]
        hit = any("hit" in sinks[p.i] for p in used)
        block = any("incoming" in sinks[p.i] for p in used)
        counts.update(
            refund119=1,
            spent119=int(bool(used)),
            made119=int(any(p.seen("block") for p in used)),
            guard119=int(block),
            hit119=int(hit),
            direct119=int(hit or block),
            guardonly119=int(block and not hit),
        )
    return counts


def observe(g):
    records, totals = original(g)
    for b in g["bosses"].values():
        has_discard = any(e[0] == "discard" for _, (_, _, _, e) in b["events"])
        ledger = raw(b, window(b, True), True) if has_discard or b["act"] == 2 else None
        if has_discard:
            _, plays = timeline(b)
            totals.update(conversions(plays, b["events"], ledger["ledger"]))
        if b["act"] != 2:
            continue
        group = "act2_" + b["room"] + "_"
        q = renewals(b["events"], ledger)
        totals[group + "seen"] += 1
        totals[group + "clear"] += int(b["cleared"])
        totals[group + "renew"] += int(q["paid118"] > 0)
        totals[group + "sustain"] += int(q["paid118"] >= 2)
    return records, totals


def finalize(k, result):
    audit_totals(result["strikes"])
    for f in (
        "g119_receipts.py",
        "g118_receipts.py",
        "g56_policy.py",
        "g117_receipts.py",
        "g116_receipts.py",
        "g114_receipts.py",
        "joyrm/late115.py",
    ):
        result["dependencies"][f] = digest(Path(f))
    Path(f"results/graph119-{k}-receipts.json").write_text(encode(result) + "\n")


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
