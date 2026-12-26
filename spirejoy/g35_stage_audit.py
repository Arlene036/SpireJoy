"""Inspect actual random weights and compare policies on a fixed out-of-sample draft panel."""

import json

import numpy as np
import torch

from g26_eval import HEROES, identity
from g26_model import SEED, Scratch
from g27_graph import COEFS
from g33_fixed import interval
from g35_design import OUT
from g35_fixed import readout, summarize
from g35_menus import lock
from g35_report import save
from g35_strict import MODELS


def state(folder):
    return torch.load(folder / "scratch.pt", map_location="cpu", weights_only=True)


def deltas(a, b, params):
    if set(a) != set(b):
        raise ValueError("incompatible checkpoints")
    result = {}
    for k, t in a.items():
        group = (
            "build"
            if k.startswith(("build.", "norm.", "base.head_ooc."))
            else "combat"
            if k.startswith(("base.blocks.1.", "base.norm.", "base.head_combat."))
            else "graph"
            if k == "edges"
            else "other"
        )
        if k not in params:
            if not torch.equal(t, b[k]):
                raise ValueError("non-trainable buffer modified")
            continue
        record = result.setdefault(group, {"total": 0, "changed": 0})
        record["total"] += t.numel()
        record["changed"] += int((t != b[k]).sum())
    return result


def gain(new, old):
    rows = list(zip(new, old, strict=True))
    return {
        str(k): {
            "swaps": sum(v[k]["top"] != u[k]["top"] for v, u in rows),
            "tv": interval(
                [0.5 * np.abs(v[k]["p"] - u[k]["p"]).sum() for v, u in rows]
            ),
            "J": interval([v[k]["value"][2] - u[k]["value"][2] for v, u in rows]),
            "floor": interval([v[k]["value"][6] - u[k]["value"][6] for v, u in rows]),
        }
        for k in (0, 1)
    }


def run():
    torch.set_num_threads(1)
    panel = json.loads((OUT / "panel.json").read_text())
    manifest = lock()
    if any(panel[k] != v for k, v in manifest.items()):
        raise ValueError("panel provenance changed")
    net = Scratch(seed=SEED)
    net.edges.requires_grad_(False)
    net.edges.copy_(torch.tensor(COEFS["strong"]))
    model_states = {k: state(path) for k, path in MODELS.items()}
    for s in (state(OUT / "victory/step0"), model_states["random"]):
        if s.keys() != net.state_dict().keys() or any(
            not torch.equal(t, s[k]) for k, t in net.state_dict().items()
        ):
            raise ValueError("weights differ from freshly constructed model")
    data = {
        "models": {k: identity(p) for k, p in MODELS.items()},
        "fixed": manifest,
        "changes": {},
    }
    for k, v in (
        ("random", "victory"),
        ("random", "pretrain"),
        ("pretrain", "finetune"),
    ):
        data["changes"][v] = deltas(
            model_states[k], model_states[v], set(dict(net.named_parameters()))
        )
    for h in HEROES:
        reads = {}
        for k, s in model_states.items():
            net.load_state_dict(s)
            reads[k] = readout(net.eval(), panel[h], False)
        data[h] = {
            "n": len(panel[h]),
            "actions": {k: summarize(v) for k, v in reads.items()},
            "pretrain": gain(reads["pretrain"], reads["random"]),
            "finetune": gain(reads["finetune"], reads["pretrain"]),
        }
        print(h, data[h]["finetune"]["1"])
    print(data["changes"])
    save("-stages", data)


if __name__ == "__main__":
    run()
