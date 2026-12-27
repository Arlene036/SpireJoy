"""Post hoc. Replace just one sampled choice by the highest-scoring action."""

from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g52_audit import ci
from g55_bank import FIELDS
from g57_context import soft
from g59_bank import rows
from g59_policy import BASE
from v8_collect import digest


def diagnostic(rs):
    diffs = []
    tv = []
    for r in rs:
        z = r["logits"].astype(float)
        q = r["returns"].mean(0)
        p = soft(z)
        # Split exact ties symmetrically, independent of simulator menu order.
        best = z == z.max()
        diffs.append(q[best].mean(0) - p @ q)
        tv.append(float(abs(best / best.sum() - p).sum() / 2))
    return {
        "n": len(rs),
        "tv": ci(np.array(tv)),
        "delta": {
            name: ci(v) for name, v in zip(FIELDS, np.array(diffs).T, strict=True)
        },
    }


def main():
    samples = list(rows("hold"))
    out = {"panel": digest(BASE / "hold/complete.json"), "code": digest(Path(__file__))}
    for h in HEROES:
        out[h] = {
            k: diagnostic([r for r in samples if r["hero"] == h and r["kind"] == k])
            for k in ("combat", "draft", "late")
        }
    Path("results/graph59-rank.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
