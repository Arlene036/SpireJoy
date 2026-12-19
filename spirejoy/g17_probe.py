"""Compare direct graph use, policy transfer, and each training treatment on identical menus."""

import json
from pathlib import Path

import numpy as np

from g7_view import page
from g15_probe import choices, inputs, panel
from g17_run import ACTORS, OUT, PAIRS, relation, write

TESTS = [
    *PAIRS,
    ("guide", "learned"),
    ("learned", "off"),
    ("heavy", "off"),
    ("guide", "left"),
    ("off", "standardOff"),
    ("guide", "reversed"),
]


def score(meta, menus, *, controls):
    pair = inputs(meta, menus)
    out = {}
    for k in ACTORS:
        spec = relation(k)
        modes = {"full": k}
        if k == "guide":
            modes.update(left="left", reverse="reversed")
        if k == "standard":
            modes["off"] = "standardOff"
        for name, rows in choices(pair, k, modes, actors=ACTORS, relation=spec).items():
            out[modes[name]] = np.stack(rows)
        if k == "guide":
            for name, w in (("heavy", 7.0), ("learned", 0.0)):
                out[name] = np.stack(
                    choices(
                        pair, k, ["full"], actors=ACTORS, relation={**spec, "lambda": w}
                    )["full"]
                )
    return out


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    panel(
        score=score,
        tests=TESTS,
        folder=OUT,
        edition=17,
        controls=(
            ("guide", "off"),
            ("learned", "off"),
            ("heavy", "off"),
            ("standard", "standardOff"),
        ),
    )
    page(OUT, "knowledge/compare17.html", extra=False)
    report = json.loads(Path("results/graph17-probe.json").read_text())
    write(
        OUT / "menu-audit.json",
        {
            k: {pair: row["changed"] for pair, row in data["moves"].items()}
            for k, data in report.items()
        },
    )
