"""Rebuild the random weights, compare serialized actors and audit the fixed graph on frozen menus."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from g26_eval import HEROES, identity
from g26_model import Scratch
from g27_graph import COEFS
from g35_stage_audit import deltas, state
from g37_fixed import summarize
from g38_measure import compare as shift
from g38_measure import sensitivity
from g40_design import OUT
from g40_fixed import compare, readout
from g40_fresh import SEED
from g40_menus import lock
from g40_restart import validate
from g41_context import partial
from g42_eval import POLICIES
from g42_export import check, raw
from g42_report import save


def graph_direction(rows):
    # Projection uses raw/off-policy scores against each menu's 1x graph direction.
    return [{0: dict(r[0], edge=r[1]["edge"])} for r in rows]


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
        anchor = {}
        for k in dict.fromkeys(("parent42", *POLICIES)):
            folder = POLICIES[k]
            base.load_state_dict(state(folder))
            if k == "combat42" and identity(folder) != check():
                raise ValueError("frozen build mismatch")
            if base.export(Path(tmp)) != identity(
                raw("combat") if k == "combat42" else folder
            ):
                raise ValueError("different serialized weights")
            tab = result["models"][k] = {
                "weights": identity(folder),
                "from_random": deltas(
                    w,
                    state(folder),
                    {k for k, p in base.named_parameters() if p.requires_grad},
                ),
            }
            for h in HEROES:
                rows = readout(base.eval(), panel[h], False)
                if k == "parent42":
                    anchor[h] = rows
                if k == "combat42" and any(
                    (a[0]["raw"] != b[0]["raw"]).any()
                    for a, b in zip(anchor[h], rows, strict=True)
                ):
                    raise ValueError("frozen draft scores shifted")
                tab[h] = {
                    "treatment": summarize(rows),
                    "context": partial(panel[h], anchor[h], rows),
                    "shift_from_parent": shift(
                        graph_direction(rows), graph_direction(anchor[h])
                    )
                    if h in anchor
                    else None,
                    "n": len(rows),
                    "on_off": compare(rows, 1, 0),
                    "four_on": compare(rows, 4, 1),
                    "decision": sensitivity(panel[h], rows),
                }
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    save("-fixed", verified())
