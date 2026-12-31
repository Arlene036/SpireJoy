"""Test one decision per unseen fight. All options share the subsequent policy."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g90_opportunities import prob
from g97_nav import probabilities
from g101_intervention import contrast, replay
from g101_validation import leave_out
from g102_bank import INDEX, read
from g103_audit import actor
from g103_play import NEW, stamp
from v8_collect import digest

KEYS = ("fixed", "control", *NEW)
PAIRS = (
    ("full", "control"),
    ("peak", "full"),
    ("full", "fixed"),
    ("control", "fixed"),
)


def tests(rows, p):
    valid = [i for i, r in enumerate(rows) if r["returns"][:, :, 6].all()]
    y = [rows[i]["returns"] for i in valid]
    if not y:
        raise ValueError("empty test")
    ci = np.stack([leave_out(x) for x in y])
    a = [np.ones(r["n_classes"]) / r["n_classes"] for r in rows]
    return {
        "menus": len(rows),
        "valid": len(y),
        "continuations": sum(x.shape[0] * x.shape[1] for x in y),
        "can_split": sum(int(np.ptp(x[:, :, 2].mean(0)) > 0) for x in y),
        "wins": int(sum(x[:, :, 0].sum() for x in y)),
        "terminal_vs_uniform": {
            tag: paired(ci[:, 0, j])
            for j, tag in enumerate(("won", "terminal_joy", "next", "three"))
        },
        "policy_vs_uniform": {
            k: contrast(rows, v, a)["outcomes"] for k, v in p.items()
        },
        "paired": {
            k + t + "-" + m + t: contrast(rows, p[k + t], p[m + t])
            for k, m in PAIRS
            for t in ("", "_net")
        },
    }


def summarize(rows, scores):
    out = {}
    for name in ["all", *HEROES, "elite", "boss", "monster"]:
        ix = [i for i, r in enumerate(rows) if name in ("all", r["hero"], r["room"])]
        out[name] = tests(
            [rows[i] for i in ix], {k: [a[i] for i in ix] for k, a in scores.items()}
        )
    return out


def main(workers):
    import json

    rows = read()
    tasks = [
        (job, "fixed", 0)
        for job, _ in map(json.loads, INDEX.read_text().splitlines()[1:])
    ]
    with ThreadPoolExecutor(workers) as pool:
        offsets = list(pool.map(replay, tasks))
    out = {}
    for k in KEYS:
        values = probabilities(actor(k), rows)
        out[k + "_net"] = values
        out[k] = [
            prob(np.log(v.clip(1e-35)) + b)
            for v, b in zip(values, offsets, strict=True)
        ]
    err = max(
        float(np.ptp(0.3 * r["logits"] - np.log(p.clip(1e-35))))
        for r, p in zip(rows, out["fixed"], strict=True)
    )
    if err > 5e-4:
        raise ValueError(("search offset mismatch", err))
    result = {
        "index": digest(INDEX),
        "source": digest(Path(__file__)),
        "actors": {k: stamp(k) for k in KEYS},
        "dependencies": {
            s: digest(Path(s))
            for s in (
                "g103_audit.py",
                "g102_bank.py",
                "g101_validation.py",
                "g101_intervention.py",
            )
        },
        "max_error": err,
        "groups": summarize(rows, out),
    }
    Path("results/graph103-probe.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        main(int(sys.argv[1]))
