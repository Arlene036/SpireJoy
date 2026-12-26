"""Rebuild the random weights, compare serialized actors and audit the fixed graph on frozen menus."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from g26_eval import HEROES, identity
from g26_model import Scratch
from g27_graph import COEFS
from g35_stage_audit import state
from g38_measure import sensitivity
from g40_design import OUT
from g40_fixed import compare, readout
from g40_fresh import SEED
from g40_menus import lock
from g40_report import save
from g40_restart import NEW, validate


def verified():
    panel = json.loads((OUT / "panel.json").read_text())
    if any(panel[k] != v for k, v in lock().items()):
        raise ValueError("panel mismatch")
    result = {"init": SEED, "panel": lock(), "models": {}}
    base = Scratch(seed=SEED)
    base.edges.requires_grad_(False)
    base.edges.copy_(torch.tensor(COEFS["strong"]))
    result["learned"] = sum(p.numel() for p in base.parameters() if p.requires_grad)
    with TemporaryDirectory() as tmp:
        initial = base.export(Path(tmp))
        for k in ("fresh", "victory"):
            x = validate(k)
            if x["protocol"]["initial"] != initial:
                raise ValueError("random initialization failure")
            w = state(OUT / "restart" / k / "step0")
            if set(base.state_dict()) != set(w) or any(
                not torch.equal(v, w[name]) for name, v in base.state_dict().items()
            ):
                raise ValueError("wrong buffers or parameters")
        result["initial"] = initial
        for k, folder in NEW.items():
            base.load_state_dict(state(folder))
            if base.export(Path(tmp)) != identity(folder):
                raise ValueError("different serialized weights")
            tab = result["models"][k] = {"weights": identity(folder)}
            for h in HEROES:
                rows = readout(base.eval(), panel[h], False)
                tab[h] = {
                    "n": len(rows),
                    "on_off": compare(rows, 1, 0),
                    "four_on": compare(rows, 4, 1),
                    "decision": sensitivity(panel[h], rows),
                }
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    save("-random", verified())
