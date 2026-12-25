"""Package only the audited offline policies and verify simulation and terminal payouts."""

import json
from pathlib import Path
from shutil import copyfile

from g10_release import archive
from g16_overlap import PACKAGE
from g19_run import BIN
from g21_data import receipt, validate
from g21_eval import DEST, check
from g21_run import (
    ACTORS,
    EXTRA,
    FOLDER,
    MAIN,
    OUT,
    ROLES,
    TEST,
    design,
    digest,
    relation,
)
from joyrm.joy17 import Joy17RewardModel


def package():
    report = json.loads(DEST.read_text())
    parity = json.loads(Path("results/graph21-parity.json").read_text())
    for arm in ("start", "fresh", "winfresh", "base", "build", "combat", "joint"):
        validate(arm)
    training = json.loads(receipt("fresh").read_text())
    if (
        report["subset_only"]
        or report["design"] != design()
        or report["locks"] != check()
        or not report["reward"] == training["inputs"]["reward"] == digest(PACKAGE)
        or not set(parity) == set(ACTORS) == set(report["cells"])
    ):
        raise ValueError("stale policies or reward")
    for key, cells in report["cells"].items():
        if set(parity[key]) != set(ROLES) or any(
            cells[h]["runs"] != len(TEST if key in MAIN else EXTRA) for h in ROLES
        ):
            raise ValueError("incomplete evaluation")
    models = {
        k: {"actor": actor, "relation": relation(k), "engine": BIN.name}
        for k, actor in ACTORS.items()
    }
    copyfile("GRAPH21_SIGNAL.md", OUT / "GRAPH21_SIGNAL.md")
    archive(
        OUT / "SpireToy-Graph21.zip",
        21,
        OUT,
        EXTRA,
        {k: FOLDER / k for k in models},
        models,
        executable=BIN,
        reviews=("GRAPH21_SIGNAL.md",),
        scorer=PACKAGE,
        judge_cls=Joy17RewardModel,
    )


if __name__ == "__main__":
    package()
