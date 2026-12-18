"""Trace generated instances in the paired replays, without changing any payout."""

import json
from collections import Counter
from pathlib import Path

from g14_collect import OUT, ROLES, read, write
from g14_first import DEST, selected
from joyrm.realized import timeline
from kg_report import load_vocab


def children(plays, key):
    """IDs are local to one fight. A returned child counts once even if played again."""
    made = {}
    used = set()
    hit = set()
    count = 0
    for p in plays.values():
        if p.key == key and not p.generated:
            count += 1
            for j, e in p.events["gen"]:
                made.setdefault(e[1], (j, e[2]))
        if p.uid not in made:
            continue
        i, name = made[p.uid]
        if not p.generated or p.i <= i or p.key != name:
            continue
        used.add(p.uid)
        if any(e[5][0] == "self" and e[2] > max(0, e[3]) for _, e in p.events["hit"]):
            hit.add(p.uid)
    return Counter(plays=count, made=len(made), used=len(used), hit=len(hit))


def main():
    vocab = load_vocab()
    dest = OUT / "forks.html"
    rows = json.loads(dest.read_text().split("const rows=")[1].split(", el=id")[0])
    totals = {}
    index = 0
    for h in ROLES:
        c = Counter()
        for _, s, g, j, b in selected(h):
            row = rows[index]
            index += 1
            _, _, offers, a, _ = g["picks"][j]
            if (s, a, b) != (row["opening"], row["on"], row["off"]):
                raise ValueError("review row mismatch")
            for k, ((kind, v), case) in enumerate(
                zip(offers, row["options"], strict=True)
            ):
                if kind != 17 or not case["win"]:
                    continue
                (run,) = read(DEST / f"{h}-{s}-{k}.gz")
                if not run["won"] or len(run["bosses"]) != 2:
                    raise ValueError("incomplete receipt")
                q = Counter()
                for boss in run["bosses"].values():
                    q.update(children(timeline(boss)[1], vocab[v][1]))
                case["children"] = q
                if k in (a, b):
                    prefix = "on_" if k == a else "off_"
                    c[prefix + "wins"] += 1
                    for field in q:
                        c[prefix + "with_" + field] += int(q[field] > 0)
                        c[prefix + field] += q[field]
        totals[h] = c
    if index != len(rows):
        raise ValueError("review length")
    base = Path("knowledge/menus.html").read_text().split("</style>")[0]
    screen = Path("knowledge/forks14.html").read_text()
    entries = json.dumps(rows, allow_nan=False, ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    dest.write_text(base + screen.replace("__DATA__", entries))
    write(Path("results/graph14-generation.json"), totals)


if __name__ == "__main__":
    main()
