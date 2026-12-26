"""Post-evaluation only. Resolve the graph signal and policy margin on fixed menus."""

from pathlib import Path

import numpy as np
import torch

from effect_rules import load_vocab
from g26_eval import encode
from g33_fixed import prob
from g45_train import bias
from g50_check import changes
from g50_eval import lock, read
from g50_menu import reference, trace
from v8_collect import digest


def decompose(r, i, off, base, zero, on, heavy):
    others = [k for k, c in enumerate(r["candidates"]) if k != i and c[0] == 17]
    if not others:
        raise ValueError("no alternative card")
    j = max(others, key=off.__getitem__)
    graph = bias(r)

    def gap(x):
        return float(x[i] - x[j])

    return {
        "runner_up": j,
        "explicit": gap(graph),
        "margin_off": gap(off),
        "upstream": gap(base) - gap(off),
        "residual": gap(zero),
        "link": gap(on) - gap(zero),
        "margin": gap(base + on),
        "x16": gap(base + heavy),
        "p": float(prob(base + on)[i]),
        "p_off": float(prob(off + zero)[i]),
        "p_x16": float(prob(base + heavy)[i]),
        "best_card": max([*others, i], key=(base + on).__getitem__),
        "top": int((base + on).argmax()),
    }


def main():
    torch.set_num_threads(1)
    vocab = load_vocab()

    def card(pair):
        k, i = pair
        return vocab[i][1].removesuffix("_CARD") if k == 17 else "SKIP"

    key = "sequence50"
    by = read(key)
    rows = []
    for run in by["Silent"]:
        hits = {
            i: (act, num)
            for act, num, options, _, i in run["picks"]
            if any(card(x) == "MASTER_PLANNER" for x in options)
        }
        if not hits:
            continue
        for r in trace(run):
            if r["index"] in hits:
                act, num = hits.pop(r["index"])
                r.update(opening=run["opening"], act=act, ordinal=num)
                rows.append(r)
        if hits:
            raise ValueError("missing menu")
    base = reference(rows)
    off = reference([dict(r, edge=np.zeros_like(r["edge"])) for r in rows])
    corrections = [changes(rows, "sequence", v) for v in (0.0, 1.0, 16.0)]
    out = []
    for r, z0, z, a, b, c in zip(rows, off, base, *corrections, strict=True):
        cards = [card(x) for x in r["candidates"]]
        idx = cards.index("MASTER_PLANNER")
        np.testing.assert_allclose(r["logits"], z + b, atol=5e-4)
        out.append(
            {
                "opening": r["opening"],
                "act": r["act"],
                "decision": r["index"],
                "cards": cards,
                "choice": r["a"],
                "feature": list(map(float, r["edge"][idx])),
                **decompose(r, idx, z0, z, a, b, c),
            }
        )
    Path("results/graph50-conflict.json").write_text(
        encode({"source": digest(Path(__file__)), "policy": lock(key), "rows": out})
        + "\n"
    )


if __name__ == "__main__":
    main()
