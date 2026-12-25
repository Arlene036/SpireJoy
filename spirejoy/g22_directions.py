"""Compare the three first joint gradients and the actual saved updates."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from g17_towers import group
from g21_collect import BASE, digest, write
from g21_credit import geometry
from g21_fit import readstate
from g21_gradient import linear_slope
from g21_readout import load
from g22_fit import MODELS, validate
from g22_sample import OUT

HEAD = "draft_out.weight"


def split(x, normal):
    d = x[HEAD].double().ravel().numpy()
    n = normal.double().ravel().numpy()

    def cat(tower):
        return np.concatenate(
            [
                x[k].ravel().numpy()
                for k in sorted(x)
                if group(k) == tower and not k.startswith("draft_out.")
            ]
        )

    return {
        "draft": d,
        "draft_orthogonal": d - n * ((n @ d) / (n @ n)),
        "other_build": cat("build"),
        "combat": cat("combat"),
    }


def compare(y):
    result = {}
    for a, b in combinations(y, 2):
        result[a + "-" + b] = {}
        for k in y[a]:
            v = geometry(y[a][k], y[b][k])
            v["norm_left"] = v.pop("norm_win")
            v["norm_right"] = v.pop("norm_joy")
            result[a + "-" + b][k] = v
    return result


def main():
    import torch

    torch.set_num_threads(1)
    base = readstate(BASE)["model"]
    # The unchanged parent and complete natural draft panel determine this
    # normal. Suffix rows have no role in the regression-slope constraint.
    normal = linear_slope(load("w1"), base[HEAD])
    gradients, updates = {}, {}
    first = None
    for k, label in MODELS.items():
        validate(k)
        receipt = json.loads(Path(f"results/graph22-{k}.json").read_text())
        path = OUT / (k + ".grad")
        if digest(path) != receipt["grad"]:
            raise ValueError("gradient digest")
        g = torch.load(path, weights_only=True, map_location="cpu")
        info = receipt["meta"]["inputs"], receipt["observations"], sorted(g)
        if first is None:
            first = info
        if first != info:
            raise ValueError("not matched")
        gradients[k] = split(g, normal)
        state = readstate(label)["model"]
        updates[k] = split({j: state[j] - base[j] for j in g}, normal)
    table = {"first_gradient": compare(gradients), "eight_step_delta": compare(updates)}
    write(Path("results/graph22-directions.json"), table)
    for name, z in table.items():
        print(
            name, {k: [round(x["cosine"], 4) for x in r.values()] for k, r in z.items()}
        )


if __name__ == "__main__":
    main()
