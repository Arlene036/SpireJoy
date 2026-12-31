"""Does the frozen retest still separate actions when both menus get one random pair?"""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from g26_eval import encode
from g65_panel import paired
from g110_bank import BASE
from v8_collect import digest

RESULT = Path("results/graph110-pairs.json")


def ratio(a, b):
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("different action spaces")
    if any(r[1] is None for r in [*a, *b]):
        return None
    return mean(
        int((a[i][1] - a[j][1]) * (b[i][1] - b[j][1]) > 0)
        for i, j in combinations(range(len(a)), 2)
    )


def report():
    path = BASE / "recheck.json"
    src, rows = json.loads(path.read_text())
    if src["source"] != digest(Path("g110_recheck.py")) or len(rows) % 8:
        raise ValueError("unexpected replays")
    hits = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(lambda: defaultdict(list))
    for j in range(0, len(rows), 8):
        x = rows[j : j + 8]
        if (
            any(r[:5] != x[0][:5] for r in x)
            or x[0][5] == x[4][5]
            or [r[-2] for r in x[:4]] != [r[-2] for r in x[4:]]
        ):
            raise ValueError("unpaired")
        h, s = x[0][:2]
        for r in (x[:4], x[4:]):
            if len({v[5] for v in r}) != 1 or len({v[-2] for v in r}) != 4:
                raise ValueError("different menus")
        for i in (0, 2):
            a, b = [ratio(x[k][-1], x[k + 1][-1]) for k in (i, i + 4)]
            if a is None or b is None:
                continue
            hits[h][s].append(b - a)
            for k, v in [("local", a), ("full", b)]:
                counts[h][k].append(v)
    return {
        "source": digest(Path(__file__)),
        "archive": digest(path),
        "heroes": {
            h: {
                "openings": len(d),
                "paired": paired([mean(x) for x in d.values()]),
                "groups": len(counts[h]["local"]),
                "local": mean(counts[h]["local"]),
                "full": mean(counts[h]["full"]),
            }
            for h, d in hits.items()
        },
    }


if __name__ == "__main__":
    result = report()
    RESULT.write_text(encode(result) + "\n")
    print(result["heroes"])
