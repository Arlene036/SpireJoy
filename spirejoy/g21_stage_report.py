"""Summarize the two fitted towers on frozen menus. Never imported by a trainer."""

import json
from pathlib import Path

import numpy as np

from g21_collect import OUT, ROLES, write

ACTORS = ("soft", "win", "guide", "off", "heavy")


def aggregate(rows):
    table = {}
    for n, h in enumerate(ROLES):
        panel = [r for r in rows if r["hero"] == n]
        z = {
            k: np.array([r["actors"][k] for r in panel])
            for k in (*ACTORS, "chronology")
        }
        picks = {k: v.argmax(1) for k, v in z.items()}
        if not np.array_equal(picks["guide"] == 3, picks["heavy"] == 3):
            raise ValueError("skip drift")
        d = (picks["guide"] != picks["soft"]) & (picks["guide"] == picks["win"])
        chronology = z["guide"] - z["chronology"]
        stats = {
            "menus": len(panel),
            "common_changes": int(d.sum()),
            "order_margin": int((np.ptp(chronology, axis=1) > 1e-5).sum()),
            "order_top": int((picks["guide"] != picks["chronology"]).sum()),
            "skip": {k: int((v == 3).sum()) for k, v in picks.items()},
            "differences": [
                r["n"]
                for j, r in enumerate(panel)
                if picks["guide"][j] != picks["win"][j]
            ],
        }
        offered = {}
        for j, r in enumerate(panel):
            cards = [card.rstrip("+") for card in r["offers"]]
            if len(cards) != 4 or cards[-1] != "跳过":
                raise ValueError("unexpected menu")
            for card in set(cards[:-1]):
                row = offered.setdefault(card, {"menus": 0, **{k: 0 for k in ACTORS}})
                row["menus"] += 1
                for k in ACTORS:
                    row[k] += int(cards[picks[k][j]] == card)
        table[h] = {**stats, "picks": offered}
    return table


def main():
    html = (OUT / "menus.html").read_text()
    rows, _ = json.JSONDecoder().raw_decode(html.split("const rows=", 1)[1])
    with np.load(OUT / "fixed.npz") as z:
        for k, v in z.items():
            np.testing.assert_array_equal(v, [r["actors"][k] for r in rows])
    report = aggregate(rows)
    receipt = json.loads(Path("results/graph21-probe.json").read_text())
    for h, t in report.items():
        if len(t["differences"]) != receipt[h]["moves"]["guide-win"]["changed"]:
            raise ValueError("inconsistent comparison")
    write(Path("results/graph21-menu-counts.json"), report)


if __name__ == "__main__":
    main()
