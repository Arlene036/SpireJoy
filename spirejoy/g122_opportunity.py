"""Evaluation only. Did the policy see playable options after drafting each card?"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g122_suite import file, read, settings
from v8_collect import digest
from v9_data import decode

OUT = Path("results/graph122-opportunity.json")
CARDS = (
    "MASTER_PLANNER",
    "CORROSIVE_WAVE",
    "GRAND_FINALE",
    "JUGGLING",
    "THRASH",
    "STOKE",
)


def one(job):
    k, r, include = job
    c, e = settings(k, r["hero"], r["opening"], False)
    wanted = r["usage"].keys() & include
    idx = vocab()
    first = {}
    flags = {
        t: {
            "picked",
            *({"drew"} if "draw" in r["usage"][t] else set()),
            *({"played"} if "play" in r["usage"][t] else set()),
        }
        for t in wanted
    }
    for _, _, opts, i, j in r["picks"]:
        a, x = opts[i]
        if a == 17 and name(idx[x][1]) in wanted:
            first.setdefault(name(idx[x][1]), j)
    if first.keys() != wanted:
        raise ValueError("unknown draft")
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "trace"
        c[5:7] = ["trace-cal", p]
        g = json.loads(execute(c, e).stdout)
        if any(r[v] != g[v] for v in ("won", "picks", "floor")):
            raise ValueError("replay mismatch")
        for row in decode(p):
            if row["dtype"] != 1 or row["n_classes"] < 2:
                continue
            options = row["cat"][row["cls_tok"], 17]
            for num in set(options[np.isin(row["cls_kind"], (1, 2))].tolist()):
                t = name(idx[num][1])
                if t not in wanted or row["index"] <= first[t]:
                    continue
                flags[t].add("legal")
                match = (options == num) & np.isin(row["cls_kind"], (1, 2))
                if match[row["a"]]:
                    flags[t].add("chose")
                if match[row["logits"].argmax()]:
                    flags[t].add("top")
    return flags


def report(k, pool):
    data = read(k)
    prior = json.loads(Path("results/graph122-" + k + "-receipts.json").read_text())
    jobs = [
        (k, r, set(prior["heroes"][h]) & set(CARDS))
        for h, v in data.items()
        for r in v
        if r["usage"].keys() & set(CARDS) & prior["heroes"][h].keys()
    ]
    out = {t: Counter() for t in CARDS}
    for flags in pool.map(one, jobs):
        for t, z in flags.items():
            out[t].update(z)
            out[t].update(
                legal_no_play=int("legal" in z and "played" not in z),
                drew_no_legal=int("drew" in z and "legal" not in z),
            )
    for h in prior["heroes"].values():
        for t in h.keys() & set(CARDS):
            if (out[t]["picked"], out[t]["played"]) != (h[t]["runs"], h[t]["used"]):
                raise ValueError("different denominator")
    return {"source": digest(file(k)), "data": out}


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        d = {k: report(k, pool) for k in ("parent", "joint")}
    OUT.write_text(encode({"code": digest(Path(__file__)), **d}) + "\n")
