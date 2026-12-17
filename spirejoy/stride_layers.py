"""Exploratory frozen layer probes. No actor updates or selection on these results."""

import json
from collections import defaultdict

from stride_collect import ROOT, TRAIN, verify_panel
from stride_data import FIT, HOLD, dataset
from stride_fit import validate
from stride_forecast import design, metrics, solve
from switch_fit import restore
from v9_collect import ROLES


def layers(model, panel):
    import torch

    from v8_model import pack

    output = defaultdict(list)
    capture = {}

    def after(key):
        def save(_module, _inputs, result):
            capture[key] = result

        return save

    def before(key):
        def save(_module, inputs):
            capture[key] = inputs[0]

        return save

    blocks = [*model.base.blocks[:3], model.build_last]
    hooks = [
        blocks[0].register_forward_pre_hook(before("input")),
        *(
            m.register_forward_hook(after("block" + str(i + 1)))
            for i, m in enumerate(blocks)
        ),
        model.build_norm.register_forward_hook(after("norm")),
        model.draft_out.register_forward_pre_hook(before("draft")),
    ]
    try:
        for i in range(0, len(panel), 24):
            rows = [r[3] for r in panel[i : i + 24]]
            b = pack(rows)
            capture.clear()
            model(b, False)
            if len(capture) != len(hooks):
                raise ValueError("incomplete actor probes")
            for name, values in capture.items():
                for j, r in enumerate(rows):
                    n = r["n_classes"]
                    z = (
                        values[j, :n]
                        if name == "draft"
                        else values[j, b.cls_pos[j, :n]]
                    )
                    output[name].append(z - z.mean(0))
    finally:
        for hook in hooks:
            hook.remove()
    return {k: torch.cat(v).double() for k, v in output.items()}


def combined(train, test, weights):
    """Concatenate both sources with equal training-set weighted squared norm."""
    import torch

    def normalize(name):
        norm = (weights @ train[name].square().sum(1)).sqrt()
        return train[name] / norm, test[name] / norm

    return tuple(
        torch.cat(pair, 1)
        for pair in zip(normalize("input"), normalize("norm"), strict=True)
    )


def run():
    import torch

    torch.set_num_threads(2)
    verify_panel(ROOT / "train", TRAIN)
    src = validate("stride")
    _, train, info = dataset(FIT)
    _, test, hold = dataset(HOLD)
    if src["training"] != info or set(FIT) & set(HOLD):
        raise ValueError("mismatched source")
    model, _ = restore()
    state = torch.load(ROOT / "stride/joint.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()
    transfer = json.loads((ROOT / "transfer.json").read_text())
    out = {
        "source": src["checkpoint"],
        "fit_digest": info["inputs"],
        "held_digest": hold["inputs"],
        "roles": {},
    }
    with torch.no_grad():
        _, w, y = design(train)
        fit = layers(model, train)
        for k in ROLES:
            rows = [r for r in test if r[1] == k]
            _, v, truth = design(rows)
            held = layers(model, rows)
            fit["combined"], held["combined"] = combined(fit, held, w)
            scores = {
                name: metrics(held[name] @ solve(x, y, w), truth, v)
                for name, x in fit.items()
            }
            for key, agent in [("input", "input"), ("norm", "stride")]:
                if scores[key] != transfer["scores"][agent][k]:
                    raise ValueError("probe disagrees with saved transfer")
            out["roles"][k] = scores
            for name, vals in scores.items():
                print(
                    k,
                    name,
                    *(
                        round(m["r2"], 5) if m["r2"] is not None else None
                        for m in vals.values()
                    ),
                    flush=True,
                )
    (ROOT / "layers.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
