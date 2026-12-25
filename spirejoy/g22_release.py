"""Package simulator, policies, independent scorer and held-out reports for offline use."""

import json
from pathlib import Path
from shutil import copyfile

from g10_release import archive
from g16_overlap import PACKAGE
from g19_run import BIN
from g22_data import RESULT, validate
from g22_eval import DEST, check
from g22_reward import SCORES
from g22_run import (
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
    validate()
    report = json.loads(DEST.read_text())
    parity = json.loads(Path("results/graph22-parity.json").read_text())
    training = json.loads(RESULT.read_text())
    if (
        report["subset_only"]
        or report["design"] != design()
        or report["locks"] != check()
        or not report["reward"] == training["source"]["reward"] == digest(PACKAGE)
        or report["calibration"] != digest(SCORES)
        or not set(parity) == set(ACTORS) == set(report["cells"])
    ):
        raise ValueError("stale policies or rewards")
    for k, cells in report["cells"].items():
        if set(parity[k]) != set(ROLES) or any(
            cells[h]["runs"] != len(TEST if k in MAIN else EXTRA) for h in ROLES
        ):
            raise ValueError("incomplete evaluation")
    cases = json.loads((OUT / "examples.json").read_text())
    if cases["locks"] != {k: report["locks"][k] for k in MAIN}:
        raise ValueError("stale examples")
    models = {
        k: {"actor": actor, "relation": relation(k), "engine": BIN.name}
        for k, actor in ACTORS.items()
    }
    copyfile("GRAPH22_METHOD.md", OUT / "GRAPH22_METHOD.md")
    copyfile("g22_payout.py", OUT / "payout.py")
    archive(
        OUT / "SpireToy-Graph22.zip",
        22,
        OUT,
        EXTRA,
        {k: FOLDER / k for k in models},
        models,
        executable=BIN,
        reviews=("GRAPH22_METHOD.md", "payout.py", "examples.json"),
        scorer=PACKAGE,
        judge_cls=Joy17RewardModel,
    )


if __name__ == "__main__":
    package()
