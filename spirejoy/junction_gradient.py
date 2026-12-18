"""First-update diagnostic. Never used for selection, scoring or inference.

Recompute only build-side gradients. Combat has separate trainable parameters.
Apply first Adam proposals to a disposable copy to distinguish competing
directions from a step overshooting small target margins.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import weave_fit
from junction_collect import ROOT
from junction_fit import LABELS
from junction_loss import batch, fork_loss
from loom_fit import RATE, objective
from relay_cache import model_for


def analyze(model, groups, rows, pairs, col):
    import torch
    from torch.nn import functional as F

    params = {k: groups[k] for k in ("build", "draft")}
    start = {k: [p.detach().clone() for p in v] for k, v in params.items()}

    def snapshot():
        out = {}
        for k, items in params.items():
            out[k] = [
                torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
                for p in items
            ]
        return out

    model.zero_grad(set_to_none=True)
    info = objective(model, (b for b in rows if b["route"] != 2), col, True)
    ppo = snapshot()
    model.zero_grad(set_to_none=True)
    before = fork_loss(model, pairs, col, True)
    contrast = snapshot()
    result = {
        "initial": before,
        "natural": {k: info[k] for k in params},
        "groups": {},
        "comparison": {},
    }
    for k in params:
        left, right = [
            torch.cat([v.flatten() for v in source[k]]).double()
            for source in (ppo, contrast)
        ]
        result["groups"][k] = {
            "ppo_norm": left.norm().item(),
            "weighted_menu_norm": right.norm().item(),
            "cosine": F.cosine_similarity(left, right, dim=0).item(),
        }
    for name, a, b, rate in (
        ("ppo", 1, 0, 1),
        ("menu", 0, 1, 1),
        ("both", 1, 1, 1),
        ("both_tenth", 1, 1, 0.1),
    ):
        opt = torch.optim.Adam(
            [{"params": v, "lr": RATE[k] * rate} for k, v in params.items()]
        )
        with torch.no_grad():
            for k, v in params.items():
                for i, p in enumerate(v):
                    p.copy_(start[k][i])
                    p.grad = a * ppo[k][i] + b * contrast[k][i]
            opt.step()
            result["comparison"][name] = fork_loss(model, pairs, col, False)
    with torch.no_grad():
        for k, v in params.items():
            for p, orig in zip(v, start[k], strict=True):
                p.copy_(orig)
    return result


def main():
    import torch

    from loom_net import groups

    torch.set_num_threads(2)
    model = model_for("binary")
    g = groups(model)
    pairs = batch()
    with TemporaryDirectory(dir=ROOT) as temp:
        rows, stats, _ = weave_fit.prepare(Path(temp))
        weave_fit.check_comparator(stats)
        data = {"fingerprint": stats["fingerprint"]}
        for col, k in enumerate(LABELS):
            data[k] = analyze(model, g, rows, pairs, col)
            print(k, data[k], flush=True)
    (ROOT / "gradient.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def checked(training):
    data = json.loads((ROOT / "gradient.json").read_text())
    for k in LABELS:
        t = training[k]
        steps = t["path"]
        if (
            t["training"]["fingerprint"] != data["fingerprint"]
            or any(
                max(
                    abs(x - y)
                    for x, y in zip(data[k]["natural"][r], steps[0][r], strict=True)
                )
                > 1e-6
                for r in ("build", "draft")
            )
            or abs(data[k]["initial"] - steps[0]["comparison"]) > 1e-6
            or (
                steps[1]["halvings"] == 0
                and abs(data[k]["comparison"]["both"] - steps[1]["comparison"]) > 1e-6
            )
        ):
            raise ValueError("different initial update")
    return data


if __name__ == "__main__":
    main()
