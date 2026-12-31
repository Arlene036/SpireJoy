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
from g116_eval import file, read, settings, stamp
from joyrm.late115 import recent
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_score import raw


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


def repeated_plays(events, graph):
    """Within a turn distinguish another copy, instance reuse, and multiple hits."""
    names = set()
    seen = set()
    hit = Counter()
    per_turn = {}
    for i, node, value in graph["ledger"]:
        if value > 0 and events[i][1][3][0] == "hit" and node is not None:
            hit[node] += 1
    for i, uid in sorted(graph["nodes"].items()):
        t, _, _, a = events[i][1]
        if a[0] != "play" or uid != a[1]:
            raise ValueError("mismatched action")
        if t < 1:
            continue
        turn = per_turn.setdefault(t, Counter())
        turn["active_turns"] = 1
        if hit[i] >= 2:
            turn["multi_hit_turns"] = 1
        if (t, a[2]) in names:
            turn["name_repeat_turns"] = 1
            if (t, uid) in seen:
                turn["same_instance_turns"] = 1
                if hit[i] > 0:
                    turn["repeat_hit_turns"] = 1
                    if any(graph["nodes"][p] != uid for p in graph["parents"][i]):
                        turn["linked_repeat_hit_turns"] = 1
        names.add((t, a[2]))
        seen.add((t, uid))
    out = Counter()
    for row in per_turn.values():
        row["name_only_turns"] = int(
            row["name_repeat_turns"] and not row["same_instance_turns"]
        )
        out.update(row)
    return out


def observe(g):
    info, counts = base_observe(g)
    fights, events, paths = [], [], Counter()
    for i in range(len(g["bosses"])):
        b = g["bosses"][str(i)]
        axes = credit(b, limit=window(b, True))[0]
        fights.append((b["act"], b["cleared"], scalar(axes)))
        path = sequences(b)
        path.update(repeated_plays(b["events"], raw(b, window(b, True), True)))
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
    for f in ("g116_receipts.py", "g114_receipts.py", "joyrm/late115.py"):
        result["dependencies"][f] = digest(Path(f))
    Path(f"results/graph116-{k}-receipts.json").write_text(encode(result) + "\n")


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
