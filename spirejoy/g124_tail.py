"""Natural terminal scores and tendency to forget earlier successful fights."""

import json
from pathlib import Path
from statistics import fmean

from g26_eval import HEROES, encode
from g65_panel import paired
from g124_play import BASE, TEST, read
from v8_collect import digest

OUT = Path("results/graph124-tail.json")
KEYS = ("L", "K", "J", "standard", "late")


def report():
    out = {"code": digest(Path(__file__)), "hashes": {}}
    data = {}
    for k in ("parent", "standard", "joint"):
        path = BASE / (k + "-scores.json")
        expected = json.loads(Path(f"results/graph124-{k}-receipts.json").read_text())
        if digest(path) != expected["scores"]:
            raise ValueError("score rows changed")
        out["hashes"][k] = digest(path)
        rows = json.loads(path.read_text())
        games = read(k)
        data[k] = {}
        for h in HEROES:
            a = [rows[h][str(s)] for s in TEST]
            for b, r, s in zip(a, games[h], TEST, strict=True):
                if s != r["opening"] or abs(b["J"] - r["complete_j"]) > 1e-7:
                    raise ValueError(("mismatched score", s, b["J"], r["complete_j"]))
            data[k][h] = a
    for h in HEROES:
        stats = {}
        for k, v in data.items():
            stats[k] = {q: fmean(b[q] for b in v[h]) for q in KEYS}
            stats[k].update(
                {
                    q: sum(b[q] for b in v[h])
                    for q in ("drops", "net_drops", "opportunities")
                }
            )
        out[h] = {
            "stats": stats,
            "paired": {
                a + "-" + b: {
                    q: paired(
                        [
                            x[q] - y[q]
                            for x, y in zip(data[a][h], data[b][h], strict=True)
                        ]
                    )
                    for q in KEYS
                }
                for a, b in (
                    ("joint", "standard"),
                    ("joint", "parent"),
                    ("standard", "parent"),
                )
            },
        }
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
