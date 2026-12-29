"""Read-only card-panel audit at actual combat decisions, separately from draft."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g89_audit import sample
from g89_eval import file, read
from g89_play import stamp
from v8_collect import digest


def prob(z):
    a = np.exp(z.astype(float) - max(z))
    return a / a.sum()


def one(job):
    h, r, ids = job
    start = {}
    for _, _, offer, idx, j in r["picks"]:
        kind, t = offer[idx]
        if kind == 17 and t in ids:
            start.setdefault(ids[t], j)
    by = {k: Counter() for k in start}
    if start:
        for tag, row in sample("full", h, r["opening"]):
            if tag != "combat" or row["dtype"] != 1:
                continue
            z = row["logits"]
            edge = row["edge"][:, 0]
            cards = np.array(
                [ids.get(int(t), "") for t in row["cat"][row["cls_tok"], 17]]
            )
            for k, j in start.items():
                hit = (cards == k) & np.isin(row["cls_kind"], (1, 2))
                if row["index"] <= j or not hit.any():
                    continue
                raw = z - edge
                by[k].update(
                    menus=1,
                    chosen=int(hit[row["a"]]),
                    raw_top=int(hit[raw.argmax()]),
                    assisted_top=int(hit[z.argmax()]),
                    raw_mass=float(prob(raw)[hit].sum()),
                    assisted_mass=float(prob(z)[hit].sum()),
                )
    return h, by


def run(n):
    src = Path("results/graph15.json")
    panel = json.loads(src.read_text())["community"]
    ids = {
        h: {
            i: name(v)
            for i, (t, v) in vocab().items()
            if t == "card" and name(v) in panel[h]
        }
        for h in HEROES
    }
    data = read("full")
    out = {h: {k: Counter() for k in panel[h]} for h in HEROES}
    with ThreadPoolExecutor(n) as pool:
        for i, (h, by) in enumerate(
            pool.map(
                one, [(role, r, ids[role]) for role in HEROES for r in data[role]]
            ),
            1,
        ):
            for k, v in by.items():
                out[h][k].update(v)
            if i % 500 == 0:
                print(h, i, flush=True)
    doc = {
        "source": digest(Path(__file__)),
        "actor": stamp("full"),
        "records": digest(file("full")),
        "sampler": digest(Path("g89_audit.py")),
        "panel": digest(src),
        "heroes": out,
    }
    Path("results/graph89-opportunities.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
