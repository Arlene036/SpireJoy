"""Self-contained local A10 package with policies, frozen scorer and verified replays."""

import json
from pathlib import Path
from shutil import copyfile

from g10_release import archive
from g16_overlap import PACKAGE
from g19_run import BIN
from g22_reward import SCORES
from g23_data import RESULT, validate
from g23_run import (
    ACTORS,
    EXTRA,
    FOLDER,
    MAIN,
    OUT,
    ROLES,
    TEST,
    design,
    digest,
    prepare,
    relation,
)
from joyrm.joy17 import Joy17RewardModel


def package():
    validate()
    report = json.loads(Path("results/graph23.json").read_text())
    parity = json.loads(Path("results/graph23-parity.json").read_text())
    training = json.loads(RESULT.read_text())
    locks = {k: prepare(k) for k in ACTORS}
    if (
        report["subset_only"]
        or report["design"] != design()
        or report["locks"] != locks
        or not report["reward"] == training["source"]["reward"] == digest(PACKAGE)
        or report["calibration"] != digest(SCORES)
        or not set(parity) == set(ACTORS) == set(report["cells"])
    ):
        raise ValueError("stale model or evaluation")
    for k, cells in report["cells"].items():
        if set(parity[k]) != set(ROLES) or any(
            cells[h]["runs"] != len(TEST if k in MAIN else EXTRA) for h in ROLES
        ):
            raise ValueError("incomplete evaluation")
    examples = json.loads((OUT / "examples.json").read_text())
    if examples["locks"] != {k: locks[k] for k in MAIN}:
        raise ValueError("stale examples")
    models = {
        k: {"actor": actor, "relation": relation(k), "engine": BIN.name}
        for k, actor in ACTORS.items()
    }
    copyfile("GRAPH23_PLAN.md", OUT / "GRAPH23_PLAN.md")
    copyfile("GRAPH23_METHOD.md", OUT / "GRAPH23_METHOD.md")
    (OUT / "payout.py").write_text(
        Path("g22_payout.py")
        .read_text()
        .replace("graph22-calibration.json", "graph23-calibration.json")
        .replace("three training rewards", "training utilities and raw rule score")
        .replace(
            '"standard": r,',
            '"raw_rule": r,\n        "joint": w * (floor + (1 - floor) * f**4),',
        )
    )
    copyfile(SCORES, Path("results/graph23-calibration.json"))
    archive(
        OUT / "SpireToy-Graph23.zip",
        23,
        OUT,
        EXTRA,
        {k: FOLDER / k for k in models},
        models,
        executable=BIN,
        reviews=("GRAPH23_METHOD.md", "GRAPH23_PLAN.md", "payout.py", "examples.json"),
        scorer=PACKAGE,
        judge_cls=Joy17RewardModel,
    )


if __name__ == "__main__":
    package()
