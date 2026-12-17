"""Diagnostic only. Can a stronger forecast fit transfer outside the fit openings?

Train a disposable copy for a fixed twelve steps on the forecast loss alone.
Never export it or choose an actor by held-out forecasting results.
"""

import json

from stride_collect import ROOT, TRAIN, verify_panel
from stride_data import FIT, HOLD, dataset
from stride_fit import validate
from stride_forecast import gradients, transfer
from switch_fit import restore


def run():
    import torch

    from v9_train import post_menu

    torch.set_num_threads(2)
    verify_panel(ROOT / "train", TRAIN)
    src = validate("stride")
    _, train, info = dataset(FIT)
    _, test, hold = dataset(HOLD)
    if src["training"] != info:
        raise ValueError("mismatched source")
    model, _ = restore()
    state = torch.load(ROOT / "stride/joint.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(state["model"])
    guard = [(role, row, None) for _, role, _, row, _ in train]
    opt = torch.optim.Adam(model.parameters(), lr=6e-5)
    stats = {}
    model.eval()
    for i in range(13):
        g, loss = gradients(model, train)
        if i in (0, 3, 12):
            stats[str(i)] = {
                "forecast": loss,
                "shift": post_menu(model, guard),
                "scores": transfer(model, train, test),
            }
            print(i, loss, stats[str(i)]["shift"], flush=True)
        if i == 12:
            break
        opt.zero_grad(set_to_none=True)
        for k, p in model.named_parameters():
            p.grad = g.get(k)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
    out = {
        "source": src["checkpoint"],
        "fit_digest": info["inputs"],
        "held_digest": hold["inputs"],
        "stats": stats,
    }
    (ROOT / "stress.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
