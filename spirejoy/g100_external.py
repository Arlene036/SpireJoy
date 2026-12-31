"""Disjoint natural openings for decision-level diagnostics. Keep restoration separate."""

from pathlib import Path

import torch

from g26_eval import HEROES, encode
from g87_schedule import curriculum
from g88_bank import load as earlier
from g97_bank import plan
from g97_joint import schedule
from g100_bank import jobs
from g100_fresh import INDEX, load
from g100_play import TEST, stamp
from g100_probes import POLICIES, TOWERS, describe, held
from v8_collect import digest


def evaluate():
    prior = {s for group in schedule() + curriculum() for _, s, *_ in group}
    prior.update(r["opening"] for r in earlier())
    prior.update(j[2] for j in plan())
    splits = {
        k: {s for part, _, s, *_ in jobs() if part == k} for k in ("train", "hold")
    }
    rows = load()
    starts = {r["opening"] for r in rows}
    if starts & (set(TEST) | prior | splits["train"] | splits["hold"]):
        raise ValueError("not independent")
    out = {
        "source": digest(Path(__file__)),
        "features": digest(Path("g100_probes.py")),
        "fresh": digest(INDEX),
        "policies": {k: stamp(k) for k in POLICIES},
        "earlier_overlap": {k: len(v & prior) for k, v in splits.items()},
        "unique": len(starts),
        "bank": describe(rows),
    }
    out["pooled"] = {t: held([r for r in rows if r["depth"] == t]) for t in TOWERS}
    for h in HEROES:
        out[h] = {}
        for t in TOWERS:
            group = [r for r in rows if r["hero"] == h and r["depth"] == t]
            out[h][t] = {
                "summary": describe(group),
                "combined": held(group),
                "act": {a: held([r for r in group if r["act"] == a]) for a in (1, 2)},
            }
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        Path("results/graph100-external.json").write_text(encode(evaluate()) + "\n")
