"""All legal action pairs. Branch scores are constants and not policy targets by name."""

import torch
from torch.nn.functional import softplus

from g26_model import batch
from joyrm.scratch27 import reward


def pair_cost(logits, scores, mask, smooth=False):
    """Return a cost per menu. Include ties in the denominator only."""
    i, j = torch.triu_indices(logits.size(1), logits.size(1), offset=1)
    valid = mask[:, i] & mask[:, j]
    gap = (scores[:, i] - scores[:, j]).detach()
    delta = logits[:, i] - logits[:, j]
    margin = delta * gap.sign()
    cost = softplus(-margin)
    if smooth:
        cost = (cost + softplus(margin)) * 0.5
    loss = torch.where(valid, gap.abs() * cost, 0.0)
    return loss.sum(1) / valid.sum(1).clamp_min(1)


def pairs(rows, weight, combat=False, smooth=False):
    ordered = sorted(rows, key=lambda r: r["n_tok"])
    for i in range(0, len(ordered), 48):
        part = ordered[i : i + 48]
        b, e, old, m = batch(part)
        target = torch.zeros_like(old)
        for j, r in enumerate(part):
            values = (
                [v["value"] for v in r["tactics"]]
                if combat
                else [reward(x, "joint") for x in r["branches"]]
            )
            if len(values) != r["n_classes"] or bool(r["is_combat"]) != combat:
                raise ValueError("missing scores")
            target[j, : len(values)] = torch.tensor(values)
        yield b, e, old, m, target, weight / len(rows), smooth
