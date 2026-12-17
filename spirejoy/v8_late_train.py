"""Replay the common update with the additional late positional sample."""

import json

import torch

from v8_fork import ROOT
from v8_fork_data import runs
from v8_fork_train import menu_eval, parent, rank_gradient, restore
from v8_late import panels
from v8_model import array, pack
from v8_train import finish_step


def train():
    late = panels()
    old = {k: list(runs(k)) for k in late}
    whole = {k: old[k] + late[k] for k in old}
    base, _ = parent()
    error = 0.0
    with torch.no_grad():
        for menu in late["train"] + late["validation"]:
            z = base(pack([array(menu["root"])]), False)[0][0]
            ref = torch.tensor(menu["root"]["logits"])
            if z.shape != ref.shape or z.argmax() != ref.argmax():
                raise ValueError("Inconsistent extended root")
            error = max(error, float((z - ref).abs().max()))
    if error > 0.003:
        raise ValueError("Extended root replay mismatch")
    model, opt, state = restore()
    rank = rank_gradient(model, whole["train"])
    result = {
        "root_error": error,
        "rank_loss": rank,
        "second": finish_step(model, opt, state["sums"]),
    }
    for part, menus in whole.items():
        result[part] = menu_eval(model, menus)
        result["early_" + part] = menu_eval(model, old[part])
        result["late_" + part] = menu_eval(model, late[part])
        result["parent_" + part] = menu_eval(base, menus)
    for combat, name in ((False, "build"), (True, "combat")):
        model.export(
            ROOT / ("extended_" + name + ".e2ew"), combat, variant="v8-extended"
        )
    torch.save(
        {"model": model.state_dict(), "optimizer": opt.state_dict(), "report": result},
        ROOT / "extended.pt",
    )
    (ROOT / "extended.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("combined validation", result["validation"])


if __name__ == "__main__":
    torch.manual_seed(81011)
    torch.set_num_threads(3)
    train()
