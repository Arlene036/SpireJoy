"""Compare direct graph use, policy transfer, and each training treatment on identical menus."""

import json
from pathlib import Path

import numpy as np

from g7_view import page
from g15_probe import choices, inputs, panel
from g20_run import ACTORS, OUT, PAIRS, relation, write

TESTS = [
    *PAIRS,
    ("off", "standard"),
    ("guide", "learned"),
    ("heavy", "guide"),
    ("heavy", "off"),
    ("guide", "chronology"),
    ("learned", "off"),
    ("standard", "standardOff"),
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
            modes.update(left="left", reverse="reversed", chronology="chronology")
        if k == "standard":
            modes["off"] = "standardOff"
        for name, rows in choices(pair, k, modes, actors=ACTORS, relation=spec).items():
            out[modes[name]] = np.stack(rows)
        if k == "guide":
            out["heavy"] = np.stack(
                choices(
                    pair, k, ["full"], actors=ACTORS, relation={**spec, "lambda": 7.0}
                )["full"]
            )
            out["learned"] = np.stack(
                choices(
                    pair, k, ["full"], actors=ACTORS, relation={**spec, "lambda": 0.0}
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
        edition=20,
        controls=(
            ("guide", "off"),
            ("learned", "off"),
            ("heavy", "off"),
            ("standard", "standardOff"),
        ),
    )
    page(OUT, "knowledge/compare20.html", extra=False)
    report = json.loads(Path("results/graph20-probe.json").read_text())
    write(
        OUT / "menu-audit.json",
        {
            k: {pair: row["changed"] for pair, row in data["moves"].items()}
            for k, data in report.items()
        },
    )
