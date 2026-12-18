"""Test initial draft-readout gradients on an independent on-policy batch.

The raw collector has no training code. Verify sampled actions, projection
features, legal logit ordering, states and return alignment before comparison.
"""

import argparse
import json

import numpy as np

from flux_observe import original
from flux_reward import possible
from loom_reward import Loom
from prism_cache import last_hidden, verify_draws
from relay_cache import model_for
from v9_collect import ROLES, digest, read
from v9_data import decode
from weave_capture import ROOT
from weave_direction import cos, extract, residuals, slopes
from weave_extend import BINARY, EXTRA, FRESH, check
from weave_reward import observe, terminal


def batch(limit):
    import torch

    torch.set_num_threads(2)
    model = model_for("binary")
    columns = ("hero", "opening", "fold", "target", "state", "score")
    data = {k: [] for k in columns}
    meta = ["train", *map(digest, [BINARY, *check()]), list(FRESH)]
    if json.loads((EXTRA / "config.json").read_text()) != meta:
        raise ValueError("unknown sample")
    errors = np.zeros(2)
    counts = {}
    for hero, role in enumerate(ROLES):
        rule = Loom(role)
        won = menus = 0
        for j, seed in enumerate(FRESH[:limit]):
            log = EXTRA / f"{role}-{seed}.gz"
            (g,) = read(log)
            rows = list(decode(log.with_suffix(".bin")))
            h = np.memmap(
                log.with_suffix(".bin.h"),
                dtype=[("tower", "<u4"), ("h", "<f4", 256)],
                mode="r",
            )
            routes, temperatures = verify_draws(role, seed, rows, g)
            if not (
                len(routes) == len(h) == g["end"]
                and g["start"] == 0
                and np.array_equal(routes == 2, h["tower"])
            ):
                raise ValueError("wrong stream")
            may = g["won"] and any(map(possible, g["bosses"].values()))
            active, _ = observe(g, may)
            slim = original(g)
            r = terminal(rule.terms(slim), active)
            won += int(slim["won"])
            selected = [
                x for i, x in enumerate(rows) if routes[i] == 0 and x["n_classes"] > 1
            ]
            if not selected:
                continue
            menus += len(selected)
            with torch.no_grad():
                features, z, state = last_hidden(model, selected, False)
            for i, x in enumerate(selected):
                idx = x["index"]
                n = x["n_classes"]
                temp = temperatures[idx]
                probs = (z[i, :n].double() / temp).softmax(-1)
                y = features[i, :n].double()
                grad = (y[x["a"]] - probs @ y).numpy() / temp
                err = [
                    abs(z[i, :n].numpy() / temp - x["logits"]).max(),
                    abs(state[i].numpy() - h["h"][idx]).max(),
                ]
                errors = np.maximum(errors, err)
                if not (errors <= 0.003).all():
                    raise ValueError("reconstruction failed")
                for k, v in zip(
                    columns,
                    (
                        hero,
                        j,
                        seed % 4,
                        [int(slim["won"]), r],
                        h["h"][idx].copy(),
                        grad,
                    ),
                    strict=True,
                ):
                    data[k].append(v)
        counts[role] = {"games": limit, "won": won, "menus": menus}
    return {k: np.array(v) for k, v in data.items()}, counts, errors.tolist()


def compare(a, b):
    def direction(data):
        return slopes(data, np.ones(max(data["opening"]) + 1, dtype=bool))

    x, y = direction(a), direction(b)
    between = cos(x, y)
    extra = cos(residuals(x), residuals(y))
    within = cos(y[:, 0], y[:, 1])
    return {
        name: {
            "win": float(between[j, 0]),
            "weave": float(between[j, 1]),
            "residual": float(extra[j]),
            "fresh_cosine": float(within[j]),
        }
        for j, name in enumerate((*ROLES, "equal_heroes"))
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--limit", type=int, choices=[4, 64, 128], default=128)
    limit = cli.parse_args().limit
    b, counts, errors = batch(limit)
    a, stamp = extract()
    result = {
        "training_fingerprint": stamp,
        "counts": counts,
        "fresh_errors": errors,
        "directions": compare(a, b),
    }
    print(result, flush=True)
    (ROOT / f"generalization-{limit}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
