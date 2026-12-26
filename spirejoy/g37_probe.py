"""Check skip selectivity against frozen continuations. Every outcome stays held out."""

import json
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g35_stage_audit import state
from g36_probe import measure
from g37_eval import POLICIES, lock
from g37_fixed import OUT, Scratch, readout
from g37_menus import lock as panel_lock
from g37_report import save
from v8_collect import digest


def main():
    torch.set_num_threads(1)
    panel = json.loads((OUT / "panel.json").read_text())
    if any(panel[k] != v for k, v in panel_lock().items()):
        raise ValueError("wrong panel")
    data = {"source": digest(Path(__file__)), "models": {}}
    for h in HEROES:
        candidates = [m for m in panel[h] if any(a == 18 for a, _ in m["opts"])]
        data[h] = {
            "no_skip": len(panel[h]) - len(candidates),
            "with_skip": len(candidates),
        }
        panel[h] = candidates
    for k, path in POLICIES.items():
        if lock(k)["model"] != identity(path):
            raise ValueError("wrong model")
        net = Scratch()
        net.load_state_dict(state(path))
        data["models"][k] = identity(path)
        for h in HEROES:
            data.setdefault(h, {})[k] = measure(
                panel[h], readout(net.eval(), panel[h], k == "pre")
            )
    save("-probe", data)


if __name__ == "__main__":
    main()
