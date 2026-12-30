"""Natural play, delayed setup and paid replays. No card-based training input."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_receipts as tracker
from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g94_burst import observe
from g94_eval import file, read
from g94_play import settings, stamp
from v8_collect import digest
from v9_data import decode


def shop(rows, expected):
    """Count the first legal shop removal menu separately from repeat opportunities."""
    out = Counter()
    for row in rows:
        kinds = row["cls_kind"]
        present = kinds == 27
        if not present.any():
            continue
        if row["dtype"] != 14:
            raise ValueError("unexpected action type")
        selected = int(present[row["a"]])
        if not out["offers"]:
            out.update(
                eligible_games=1,
                first_choice=selected,
                first_top=int(present[row["logits"].argmax()]),
                first_mass=float(tracker.prob(row["logits"])[present].sum()),
            )
        out.update(offers=1, selected=selected)
    if out["selected"] != expected:
        raise ValueError("shop records do not reconcile")
    out.update(paid_games=int(expected > 0))
    return out


def one(job):
    execute = tracker.execute
    extra = []

    def logged(c, e):
        proc = execute(c, e)
        g = json.loads(proc.stdout)
        extra.append((observe(g), shop(decode(c[6]), g["removals"])))
        return proc

    with patch.multiple(tracker, settings=settings, execute=logged):
        result = tracker.one(job)
    (audit,) = extra
    return (*result, *audit)


def report(k, n):
    panel = Path("results/graph15.json")
    names = json.loads(panel.read_text())["community"]
    games = read(k)
    index = {
        h: {
            i: name(t)
            for i, (kind, t) in vocab().items()
            if kind == "card" and name(t) in names[h]
        }
        for h in HEROES
    }
    records = {h: {t: Counter() for t in names[h]} for h in HEROES}
    bosses, chain = Counter(), Counter()
    rows = []
    shops = {h: Counter() for h in HEROES}
    strikes = {h: Counter() for h in HEROES}
    data = [(k, r, index[h]) for h in HEROES for r in games[h]]
    with ProcessPoolExecutor(n) as pool:
        for j, (h, c, b, y, burst, store) in enumerate(pool.map(one, data)):
            r = data[j][1]
            if r["hero"] != h:
                raise ValueError("order")
            for t, val in c.items():
                records[h][t].update(val)
            bosses.update(b)
            chain.update(y)
            strikes[h].update(burst)
            shops[h].update(store)
            if (
                b.get("paid_8_redrawn")
                or y.get("empty_paid")
                or any(v.get("repeated") for v in c.values())
            ):
                rows.append(
                    {
                        "hero": h,
                        "seed": r["opening"],
                        "J": r["complete_j"],
                        "floor": r["floor"],
                        "won": r["won"],
                        "paid_8_redrawn": b.get("paid_8_redrawn", 0),
                        "refund_paid": y.get("empty_paid", 0),
                        "reused": [t for t, v in c.items() if v.get("repeated")],
                    }
                )
            if (j + 1) % 500 == 0:
                print(k, j + 1, flush=True)
    out = {
        "source": digest(Path(__file__)),
        "tracker": digest(Path("g91_receipts.py")),
        "actor": stamp(k),
        "data": digest(file(k)),
        "panel": digest(panel),
        "heroes": records,
        "bosses": bosses,
        "refunds": chain,
        "contrast": digest(Path("g94_burst.py")),
        "strikes": strikes,
        "shops": shops,
    }
    Path(f"runs/g94/{k}-examples.json").write_text(encode(rows) + "\n")
    Path(f"results/graph94-{k}-receipts.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]))
