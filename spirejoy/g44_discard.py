"""Compare probabilities on identical held-out, mixed single-discard menus."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from g26_eval import STREAM, encode
from g33_fixed import interval, prob
from g43_choices import events
from g44_eval import read
from g44_fixed import predict
from g44_play import OUT, POLICIES, PRE, collect
from g44_probe import BIN
from v9_data import decode


def examples():
    rows = []
    masks = []
    with TemporaryDirectory() as d, patch("g44_play.BIN", BIN):
        f = Path(d) / "all"
        for case, src in enumerate(read("parent44")["Silent"]):
            count = src["choices44"].get("menus", 0)
            if not count:
                continue
            _, g, diag = collect(
                POLICIES["parent44"], "Silent", src["opening"], STREAM, save=f
            )
            wanted = {
                (r["battle"], r["index"]) for r in events([(*a, a[3]) for a in diag], g)
            }
            if len(wanted) != count:
                raise ValueError("inconsistent discard filter")
            items = [r for r in decode(f) if r["dtype"] == 2]
            for r, (room, i, _, z, c, _, flags) in zip(items, diag, strict=True):
                if r["a"] != c or not np.allclose(z, r["logits"]):
                    raise ValueError("misaligned menus")
                if (room, i) in wanted:
                    rows.append({**r, "case": case})
                    masks.append(np.asarray(flags, dtype=bool))
    return rows, masks


def summarize(rows, masks, logits, reference):
    gains = defaultdict(list)
    p = []
    top = 0
    for r, m, z, a in zip(rows, masks, logits, reference, strict=True):
        top += int(m[z.argmax()])
        p.append(float(prob(z)[m].sum()))
        gains[r["case"]].append(p[-1] - float(prob(a)[m].sum()))
    return {
        "top": top,
        "mean": float(np.mean(p)),
        "change_by_root": interval([np.mean(x) for x in gains.values()]),
    }


def run():
    rows, masks = examples()
    ref = predict(rows, PRE)
    out = {"n": len(rows), "roots": len({r["case"] for r in rows})}
    out["parent"] = summarize(rows, masks, ref, ref)
    for k in ("choice", "choice_clear"):
        for zero in (True, False):
            out[k + ("_no_projection" if zero else "")] = summarize(
                rows, masks, predict(rows, OUT / k, zero=zero), ref
            )
    Path("results/graph44-discard.json").write_text(encode(out) + "\n")
    print(out)


if __name__ == "__main__":
    run()
