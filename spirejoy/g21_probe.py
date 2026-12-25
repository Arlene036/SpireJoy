"""Factor draft scale, additional training and graph inference on the same menus."""

import json
import sys
from pathlib import Path

import numpy as np

from g7_view import page
from g15_probe import choices, inputs, panel
from g21_collect import SCALE, write
from g21_fit import validate
from g21_run import ACTORS, OUT, relation

INITIAL = [
    ("soft", "parent"),
    ("soft", "softOff"),
    ("parent", "parentOff"),
    ("softOff", "parentOff"),
]
TESTS = [
    ("guide", "soft"),
    ("guide", "win"),
    ("guide", "parent"),
    ("guide", "reference"),
    ("guide", "first"),
    ("first", "soft"),
    ("first", "w1"),
    ("win", "w1"),
    ("win", "soft"),
    ("guide", "off"),
    ("off", "softOff"),
    ("guide", "left"),
    ("guide", "reversed"),
    ("guide", "chronology"),
    ("heavy", "guide"),
    ("guide", "learned"),
    ("learned", "off"),
    *INITIAL,
]
STAGE = {"first": "g21_first", "w1": "g21_w1"}


def score(meta, menus, *, controls, initial=False):
    pair = inputs(meta, menus)
    actors = (
        {"soft": ACTORS["soft"], "parent": ACTORS["parent"]}
        if initial
        else {**ACTORS, **STAGE}
    )
    out = {}
    for k, label in actors.items():
        spec = validate(label) if k in STAGE else relation(k)
        variants = {k: ("full", spec)}
        if k in ("parent", "soft"):
            variants[k + "Off"] = (
                "full",
                {**spec, "scale": 0.0, "gain": 0.0, "lambda": 0.0},
            )
        if k == "guide":
            variants.update(
                left=("left", spec),
                reversed=("reverse", spec),
                chronology=("chronology", spec),
                heavy=("full", {**spec, "lambda": 7.0}),
                learned=("full", {**spec, "lambda": 0.0}),
            )
        for key, (mode, params) in variants.items():
            out[key] = np.stack(
                choices(pair, k, [mode], actors=actors, relation=params)[mode]
            )
    for k in ("parentOff", "softOff"):
        if not np.isfinite(out[k]).all():
            raise ValueError("nonfinite")

    def center(z):
        return z - z[:, [-1]]

    np.testing.assert_allclose(
        center(out["softOff"]), SCALE * center(out["parentOff"]), atol=0.0001
    )
    if not initial:
        np.testing.assert_array_equal(out.pop("build"), out["guide"])
        np.testing.assert_array_equal(out.pop("combat"), out["soft"])
    return out


def main(initial):
    import torch

    torch.set_num_threads(2)
    folder = OUT / "initial" if initial else OUT
    folder.mkdir(exist_ok=True, parents=True)
    edition = "21-initial" if initial else "21"
    controls = [("soft", "softOff"), ("parent", "parentOff")]
    if not initial:
        controls.extend([("guide", "off"), ("learned", "off"), ("heavy", "off")])
    panel(
        score=lambda *a, **kw: score(*a, initial=initial, **kw),
        tests=INITIAL if initial else TESTS,
        folder=folder,
        edition=edition,
        controls=controls,
    )
    report = json.loads(Path(f"results/graph{edition}-probe.json").read_text())
    write(
        folder / "menu-audit.json",
        {
            k: {p: v["changed"] for p, v in row["moves"].items()}
            for k, row in report.items()
        },
    )
    if not initial:
        page(OUT, "knowledge/compare21.html", extra=False)


if __name__ == "__main__":
    main("--initial" in sys.argv)
