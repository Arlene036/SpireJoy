"""Separate transfer into the plain tower from direct graph use at inference."""

import sys
from pathlib import Path

import numpy as np

from g7_view import page
from g15_probe import choices, inputs, panel, verify
from g16_run import ARMS, OUT, PAIRS, ROLES, TEST, config, write
from g16_support import evaluate

TESTS = PAIRS + [
    ("guide", "chronology"),
    ("guide", "reversed"),
    ("guide", "left"),
    ("off", "zero"),
    ("guide", "learned"),
    ("learned", "off"),
    ("guide", "single"),
    ("guide", "heavy"),
    ("heavy", "off"),
    ("standard", "standardOff"),
]


def score(meta, menus, *, controls):
    pair = inputs(meta, menus)
    result = {}
    for k in ARMS:
        modes = {"full": k}
        if controls and k == "guide":
            modes.update(
                chronology="chronology",
                reverse="reversed",
                left="left",
                single="single",
            )
        r = config(k)
        for m, rows in choices(pair, k, modes, actors=ARMS, relation=r).items():
            result[modes[m]] = np.stack(rows)
        if k == "guide":
            for label, v in (("learned", 0.0), ("heavy", 7.0)):
                rows = choices(
                    pair, k, ["full"], actors=ARMS, relation={**r, "lambda": v}
                )
                result[label] = np.stack(rows["full"])
    return result


if __name__ == "__main__":
    import torch

    torch.set_num_threads(3)
    if "--verify" in sys.argv:
        write(
            Path("results/graph16-parity.json"),
            {
                k: {
                    h: verify(
                        k,
                        h,
                        relation=config(k),
                        actors=ARMS,
                        folder=OUT / "test",
                        seed=TEST[0],
                    )
                    for h in ROLES
                }
                for k in ARMS
            },
        )
    else:
        panel(
            score=score,
            tests=TESTS,
            folder=OUT,
            edition=16,
            extra_audit=evaluate,
            controls=(
                ("guide", "off"),
                ("strong", "strongOff"),
                ("heavy", "off"),
                ("learned", "off"),
                ("standard", "standardOff"),
            ),
        )
        page(OUT, "knowledge/compare16.html", extra=False)
