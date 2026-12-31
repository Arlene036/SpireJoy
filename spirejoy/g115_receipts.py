"""Measure turn co-occurrence separately from linked action outcomes."""

import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import itertools

import g111_receipts as audit
from g26_eval import encode
from g108_receipts import audit_totals
from g114_receipts import base_observe, sequences
from g115_play import file, read, settings, stamp
from joyrm.late115 import recent
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest


def windows(fights):
    """Compare expectation, recency, and late observed play on identical outcomes."""
    values = [q for _, _, q in fights]
    avg = sum(values) / max(1, len(values))
    late = recent(values)
    out = Counter(mean_j=avg, recent=late, gap=late - avg)
    if fights and not fights[-1][1]:
        out.update(
            loss_n=1,
            final_loss_lift=int(late > recent(values[:-1]) + 1e-8),
            high_loss=int(late >= 0.70),
            high_mean_loss=int(avg >= 0.70),
        )
    if len(fights) >= 6:
        out.update(six=1, first3=sum(values[:3]) / 3, last3=sum(values[-3:]) / 3)
    for act in (1, 2, 3):
        q = [v for a, _, v in fights if a == act]
        if q:
            out[f"act{act}_runs"] += 1
            out[f"act{act}_J"] += sum(q) / len(q)
    return out


def recurrence(rows):
    """A run can have many pairs, but counts at most once for run incidence."""
    result = Counter()
    for key in ("burn_turns", "reuse_to_hit", "discard_turns", "auto_to_hit", "linked"):
        both = [
            left["cleared"] and right["cleared"]
            for left, right in itertools.pairwise(rows)
            if left[key] and right[key]
        ]
        result[key + "_pairs"] = len(both)
        result[key + "_paired_runs"] = int(bool(both))
        result[key + "_paired_clears"] = int(any(both))
    return result


def observe(g):
    info, counts = base_observe(g)
    fights, events, paths = [], [], Counter()
    for i in range(len(g["bosses"])):
        b = g["bosses"][str(i)]
        axes = credit(b, limit=window(b, True))[0]
        fights.append((b["act"], b["cleared"], scalar(axes)))
        path = sequences(b)
        paths.update(path)
        events.append(
            Counter(
                path,
                cleared=b["cleared"],
                linked=axes["chain"] > 0 and axes["flow"] > 0,
            )
        )
    counts.update(paths)
    for k, n in paths.items():
        counts[k + "_runs"] += int(n > 0)
    counts.update(recurrence(events))
    counts.update(windows(fights))
    return info, counts


def finalize(k, result):
    audit_totals(result["strikes"])
    for f in ("g115_receipts.py", "g114_receipts.py", "joyrm/late115.py"):
        result["dependencies"][f] = digest(Path(f))
    Path(f"results/graph115-{k}-receipts.json").write_text(encode(result) + "\n")


def binding():
    return patch.multiple(
        audit,
        observe=observe,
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
