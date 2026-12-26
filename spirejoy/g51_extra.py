"""Sharpen only the learned combat head, with no change to the build distribution."""

import json
from pathlib import Path

from g26_eval import encode
from g51_bank import ROOT
from g51_play import ARMS, model
from v8_collect import digest

TEMPS = {"cold": 0.25, "cool": 0.45, "ice": 0.08}
EXTRA = {
    "freeplan51": ("ref49", "free", "all", True, 1),
    **{k + "51": ("ref49", k, "all", True, None) for k in TEMPS},
}


def install():
    for key, val in EXTRA.items():
        if ARMS.setdefault(key, val) != val:
            raise ValueError("changed treatment")


def export():
    import torch

    from g26_train import checkpoint
    from g39_model import Context

    model("free51")
    p = ROOT / "free"
    for k, t in TEMPS.items():
        net = Context(True)
        net.load_state_dict(torch.load(p / "scratch.pt", weights_only=True))
        with torch.no_grad():
            net.base.head_combat.out.weight.div_(t)
            net.base.head_combat.out.bias.div_(t)
        out = ROOT / k
        info = json.loads((p / "training.json").read_text())
        base = info["weights"]
        info.update(
            name=k,
            temp=t,
            weights=checkpoint(net, out),
            tensor=digest(out / "scratch.pt"),
            derived_from=base,
        )
        info["files"]["g51_extra.py"] = digest(Path("g51_extra.py"))
        if any(info["weights"][a] != base[a] for a in ["edges"]):
            raise ValueError("graph changed")
        (out / "training.json").write_text(encode(info))


if __name__ == "__main__":
    export()
