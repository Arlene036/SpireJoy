"""Do successful simulated alternatives receive probability, including the outside option?"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g33_fixed import interval, prob
from g44_data import OUT, PRE
from g44_fixed import predict
from g44_train import load, values, weights


def pair_audit(z0, z1, bias):
    # Both scores exclude the explicit additive graph. Keep only ordered, distinct graph pairs.
    favored = bias[:, None] > bias[None, :] + 1e-7
    raw0 = z0[:, None] - z0[None, :]
    raw1 = z1[:, None] - z1[None, :]
    return Counter(
        comparable=int(favored.sum()),
        oppose_before=int((favored & (raw0 < 0)).sum()),
        oppose_after=int((favored & (raw1 < 0)).sum()),
        reinforced=int((favored & (raw1 > raw0)).sum()),
    )


def audit(rows):
    coeff = np.asarray(json.loads((PRE / "edges.json").read_text())["coefficients"])
    totals = Counter()
    delta = []
    bias_delta = []
    p_old = []
    p_new = []
    skip_pairs = []
    dominant = []
    for r, z1 in zip(rows, predict(rows, OUT / "draft"), strict=True):
        z0 = r["logits"].astype(float)
        effect = np.asarray(r["edge"]) @ coeff
        totals.update(pair_audit(z0 - effect, z1 - effect, effect))
        if np.ptp(effect) > 1e-7:
            totals["active"] += 1
            bias_delta.append(float((prob(z1 - effect) - prob(z0 - effect)) @ effect))
            totals["raw_disagrees"] += int(
                effect[(z1 - effect).argmax()] < effect.max() - 1e-7
            )
        mask = r["cls_kind"] == 18
        if not mask.any():
            continue
        if mask.sum() != 1:
            raise ValueError("ambiguous outside action")
        totals["eligible"] += 1
        q = values(r)
        w = weights(q)
        base = prob(z0)
        new = prob(z1)
        card = base[~mask]
        gap = q[:, mask].ravel() - q[:, ~mask] @ (card / card.sum())
        delta.append(float(gap.mean()))
        totals["above_mixture"] += int((gap > 1e-9).all())
        totals["above_every_card"] += int((w[mask][:, ~mask] > 0).all())
        totals["below_every_card"] += int((w[~mask][:, mask] > 0).all())
        p_old.append(float(base[mask].sum()))
        p_new.append(float(new[mask].sum()))
        if (w[mask][:, ~mask] > 0).all():
            dominant.append([p_old[-1], p_new[-1]])
            totals["top_skip"] += int(mask[new.argmax()])
        if (gap > 1e-9).all():
            skip_pairs.append(p_new[-1] - p_old[-1])
    return {
        "counts": totals,
        "dominant": np.mean(dominant, axis=0).tolist() if dominant else None,
        "skip_vs_parent_cards": interval(delta),
        "p_skip_before": float(np.mean(p_old)),
        "p_skip_after": float(np.mean(p_new)),
        "skip_change_if_above": interval(skip_pairs),
        "graph_alignment_change": interval(bias_delta),
    }


def main():
    rows, _ = load("panel")
    summary = {h: audit([r for r in rows[10] if r["hero"] == h]) for h in HEROES}
    Path("results/graph44-draft.json").write_text(encode(summary) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
