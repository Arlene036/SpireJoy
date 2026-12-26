"""Separate general smoothing from attention to outcomes on fixed draft menus."""

import json
from pathlib import Path

import numpy as np
import torch

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g26_model import Scratch
from g33_fixed import interval, prob
from g34_credit import identify
from g34_design import ARMS, OUT
from g34_eval import POLICIES
from g34_fixed import infer
from g34_menus import lock


def compare(menus, output):
    vocab = load_vocab()
    filtered = []
    spares = []
    others = []
    for m, r in zip(menus, output, strict=True):
        z = np.asarray(m["logits"])
        v = np.asarray(m["values"])
        old = prob(z)
        new = r["p"]
        change = new - old
        rank = identify(z, v[:3, :, 1])
        skip = [a for a, (t, _) in enumerate(m["opts"]) if t == 18]
        if not rank or not rank[-1]:
            others.extend(float(change[i]) for i in skip)
            continue
        i, j, _ = rank
        rivals = old < 0.01
        rivals[i] = False
        if rivals.any():
            spares.append(float(change[i] - change[rivals].mean()))
        t, num = m["opts"][i]
        filtered.append(
            {
                "floor": m["floor"],
                "winner": "skip" if t == 18 else vocab[num][1],
                "previous": float(old[i]),
                "current": float(new[i]),
                "first": int(i == new.argmax()),
                "lead": float(v[3:, i, 1].mean() - v[3:, j, 1].mean()),
            }
        )
    skips = [x["current"] - x["previous"] for x in filtered if x["winner"] == "skip"]
    return {
        "examples": filtered,
        "number": len(spares),
        "relative": interval(spares),
        "positive_skip": interval(skips),
        "other_skip": interval(others),
    }


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    fixed = json.loads(Path("results/graph34-fixed.json").read_text())
    panel = json.loads((OUT / "panel.json").read_text())
    if fixed["inputs"] != lock():
        raise ValueError("unmatched audit")
    result = {}
    for k in ARMS:
        p = POLICIES[k]
        if identity(p) != fixed["models"][k]:
            raise ValueError("different policy")
        net = Scratch()
        net.load_state_dict(
            torch.load(p / "scratch.pt", weights_only=True, map_location="cpu")
        )
        result[k] = {}
        for h in HEROES:
            x = compare(panel[h], infer(panel[h], net.eval(), k == "win"))
            avg = np.mean([r["current"] for r in x["examples"]])
            if not np.isclose(avg, fixed[h]["actors"][k]["confirmed"][0]):
                raise ValueError("wrong subgroup")
            result[k][h] = x
            print(
                h,
                k,
                x["number"],
                round(x["relative"][0], 3),
                round(x["positive_skip"][0], 4),
                round(x["other_skip"][0], 4),
                sum(y["first"] for y in x["examples"]),
            )
    Path("results/graph34-specificity.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    run()
