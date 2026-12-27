"""Interchange the first draft distribution with both policies continuing from the same public state."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g53_audit import infer
from g65_panel import FOLDER, KEYS, ROOTS, table
from g65_policy import birth, path
from v8_collect import digest


def main():
    torch.set_num_threads(1)
    p = Path("results/graph65-panel.json")
    ref = json.loads(p.read_text())
    all_rows = []
    tokens = []
    checked = []
    out = {"panel": digest(p), "code": digest(Path(__file__)), "models": {}}
    for s in ROOTS:
        for h in HEROES:
            source = FOLDER / f"{h}-{s}.json"
            checked.append(digest(source))
            r = json.loads(source.read_text())
            all_rows.append(r)
            if r["status"] != "ok":
                continue
            f = source.with_suffix(".npz")
            if digest(f) != r["tokens"]:
                raise ValueError("changed menu")
            with np.load(f) as b:
                tokens.append({k: v.item() if v.ndim == 0 else v for k, v in b.items()})
            r["extra"] = {}
    if ref["order"] != checked:
        raise ValueError("changed outcomes")
    for name in (*KEYS, "win", "bare", "resume", "explore"):
        net = birth("full")
        actor = path(name, 112) if name in ("resume", "explore") else path(name)
        model = actor / "scratch.pt"
        net.load_state_dict(torch.load(model, weights_only=True))
        out["models"][name] = digest(model)
        logits = infer(net.eval(), tokens, "base")
        for r, z in zip(
            (x for x in all_rows if x["status"] == "ok"), logits, strict=True
        ):
            if name in KEYS:
                np.testing.assert_allclose(z, r["actors"][name]["z"], atol=5e-4)
            else:
                r["extra"][name] = z.astype(float)
    for h in HEROES:
        out[h] = table([r for r in all_rows if r["hero"] == h], True)
        if out[h]["branches"] != ref[h]["branches"]:
            raise ValueError("changed branch count")
    Path("results/graph65-matched.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
