"""Compare direct graph use, policy transfer, and each training treatment on identical menus."""

import json
from pathlib import Path

import numpy as np

from g7_view import page
from g15_probe import choices, inputs, panel
from g18_run import ACTORS, OUT, PAIRS, relation, write

TESTS = [
    *PAIRS,
    ("guide", "learned"),
    ("learned", "off"),
    ("stale", "staleOff"),
    ("guide", "left"),
    ("off", "staleOff"),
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
        if k == "stale":
            modes["off"] = "staleOff"
        for name, rows in choices(pair, k, modes, actors=ACTORS, relation=spec).items():
            out[modes[name]] = np.stack(rows)
        if k == "guide":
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
        edition=18,
        controls=(
            ("guide", "off"),
            ("learned", "off"),
            ("heavy", "off"),
            ("stale", "staleOff"),
        ),
    )
    page(OUT, "knowledge/compare18.html", extra=False)
    report = json.loads(Path("results/graph18-probe.json").read_text())
    write(
        OUT / "menu-audit.json",
        {
            k: {pair: row["changed"] for pair, row in data["moves"].items()}
            for k, data in report.items()
        },
    )
