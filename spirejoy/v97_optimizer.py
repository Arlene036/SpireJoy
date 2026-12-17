"""Decompose one Adam update of the Build policy head. No optimizer mutation."""

import json

import torch

from v9_train import LR, restore
from v97_run import CONTROL, MODEL, OUT, SCALE, SOURCE


@torch.no_grad()
def measure():
    initial, before = restore(SOURCE)
    reference, _ = restore(CONTROL)
    trial, after = restore(MODEL)
    params = after.param_groups[0]
    beta, beta2 = params["betas"]
    if params["amsgrad"] or params["weight_decay"]:
        raise ValueError("expected plain Adam")
    parts = []
    for a, b, c in zip(
        *(m.base.head_ooc.parameters() for m in [initial, reference, trial]),
        strict=True,
    ):
        old, new = before.state[a], after.state[c]
        n = int(new["step"])
        if n != int(old["step"]) + 1:
            raise ValueError("expected one optimizer step")
        denominator = (new["exp_avg_sq"].double() / (1 - beta2**n)).sqrt() + params[
            "eps"
        ]
        factor = -LR * SCALE / (1 - beta**n) / denominator
        momentum = beta * old["exp_avg"].double() * factor
        current = new["exp_avg"].double() * factor - momentum
        actual = c.double() - a.double()
        torch.testing.assert_close(momentum + current, actual, atol=1e-6, rtol=1e-5)
        parts.append(
            torch.stack(
                [
                    x.flatten()
                    for x in [momentum, current, actual, c.double() - b.double()]
                ]
            )
        )
    m, g, step, diff = torch.cat(parts, dim=1)
    return {
        "head_tensors": len(parts),
        "prior_moment_norm": float(m.norm()),
        "current_gradient_norm": float(g.norm()),
        "cosine": float(torch.cosine_similarity(m, g, dim=0)),
        "update_norm": float(step.norm()),
        "change_from_control": float(diff.norm()),
        "relative_change": float(diff.norm() / step.norm()),
        "max_reconstruction_error": float((m + g - step).abs().max()),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(result := measure())
    (OUT / "optimizer.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
