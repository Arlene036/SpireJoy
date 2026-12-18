"""Exploratory dose escalation. Reuse the same optimizer and all three start sets."""

import json
from pathlib import Path

from g6_fit import common_forks, fit
from g6_panel import PANEL
from g6_run import ARMS, OUT, ROLES, TRAIN, digest, manifest, run, spec, write
from kg_run import ROOT

NAME = "triple"
ACTOR = "rel6" + NAME
EXTRA = OUT / "extra"


def register():
    if ARMS.setdefault(NAME, (3, False)) != (3, False):
        raise ValueError("dose mismatch")
    return spec(NAME)


def trained():
    initial = register()
    path = ROOT / ACTOR
    summary = json.loads((path / "summary.json").read_text())
    if (
        summary["inputs"] != manifest("parent", initial, TRAIN, True)
        or digest(path / "relation.json") != summary["relation"]
        or any(digest(Path(k)) != v for k, v in summary["source"].items())
    ):
        raise ValueError("supplementary model drift")
    return json.loads((path / "relation.json").read_text())


def main():
    import torch

    torch.set_num_threads(3)
    initial = register()
    write(
        OUT / "extra-plan.json",
        {
            "starts": PANEL,
            "model": initial,
            "roles": ROLES,
            "protocol": digest(Path(__file__)),
        },
    )
    run([(OUT / ("train-" + NAME), "parent", initial)], TRAIN, True, 5)
    fit(NAME, *common_forks())
    run([(EXTRA, ACTOR, trained())], PANEL, False, 7)


if __name__ == "__main__":
    main()
