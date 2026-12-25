"""Disentangle changing terminal utility from inference-time graph effects."""

import json
from pathlib import Path

import numpy as np

from g7_view import page
from g15_probe import choices, inputs, panel
from g21_collect import write
from g22_run import ACTORS, OUT, relation

CONTROLS = [
    ("guide", "off"),
    ("win", "winOff"),
    ("standard", "standardOff"),
    ("soft", "softOff"),
    ("heavy", "off"),
    ("learned", "off"),
]
TESTS = [
    ("guide", "win"),
    ("guide", "standard"),
    ("standard", "win"),
    ("guide", "soft"),
    ("win", "soft"),
    ("standard", "soft"),
    ("off", "winOff"),
    ("off", "standardOff"),
    ("standardOff", "winOff"),
    ("off", "softOff"),
    ("guide", "left"),
    ("guide", "reversed"),
    ("guide", "chronology"),
    ("heavy", "guide"),
    ("guide", "learned"),
    *CONTROLS,
]


def score(meta, menus, *, controls):
    pair = inputs(meta, menus)
    out = {}
    for k in ACTORS:
        spec = relation(k)
        variants = {k: ("full", spec)}
        if k in ("win", "standard", "soft"):
            variants[k + "Off"] = (
                "full",
                {**spec, "gain": 0.0, "scale": 0.0, "lambda": 0.0},
            )
        if k == "guide":
            variants.update(
                left=("left", spec),
                reversed=("reverse", spec),
                chronology=("chronology", spec),
                learned=("full", {**spec, "lambda": 0.0}),
            )
        for key, (mode, params) in variants.items():
            out[key] = np.stack(
                choices(pair, k, [mode], actors=ACTORS, relation=params)[mode]
            )
            if not np.isfinite(out[key]).all():
                raise ValueError("nonfinite")
    return out


def main():
    import torch

    torch.set_num_threads(2)
    panel(score=score, tests=TESTS, folder=OUT, edition=22, controls=CONTROLS)
    report = json.loads(Path("results/graph22-probe.json").read_text())
    write(
        OUT / "menu-audit.json",
        {
            k: {p: v["changed"] for p, v in r["moves"].items()}
            for k, r in report.items()
        },
    )
    page(OUT, "knowledge/compare22.html", extra=False)


if __name__ == "__main__":
    main()
