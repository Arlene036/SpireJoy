"""Package only the audited offline policies and verify simulation and terminal payouts."""

import json
from pathlib import Path

from g10_release import archive
from g16_overlap import PACKAGE
from g18_data import receipt
from g19_run import BIN
from g20_eval import DEST, check
from g20_run import (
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
    parity = json.loads(Path("results/graph20-parity.json").read_text())
    training = json.loads(receipt("guide").read_text())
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
    archive(
        OUT / "SpireToy-Graph20.zip",
        20,
        OUT,
        EXTRA,
        {k: FOLDER / k for k in models},
        models,
        executable=BIN,
        reviews=("review.md",),
        scorer=PACKAGE,
        judge_cls=Joy17RewardModel,
    )


if __name__ == "__main__":
    package()
