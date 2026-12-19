"""Package only the audited offline policies and verify simulation and terminal payouts."""

import json
from pathlib import Path

from g10_release import archive
from g16_overlap import PACKAGE
from g18_data import receipt
from g19_eval import DEST, check
from g19_mixer import spec as without_mixer
from g19_run import (
    ACTORS,
    BIN,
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
from g19_weight import spec as doubled
from joyrm.joy17 import Joy17RewardModel


def package():
    report = json.loads(DEST.read_text())
    parity = json.loads(Path("results/graph19-parity.json").read_text())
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
    for name, label, fn in (
        ("heavy", "weight", doubled),
        ("unmixed", "mixer", without_mixer),
    ):
        row = json.loads(Path(f"results/graph19-{label}.json").read_text())
        x = fn(name)
        folder = FOLDER / name
        if (
            row["seal"] != digest(folder / "lock.json")
            or json.loads((folder / "relation.json").read_text()) != x
            or set(row["parity"]) != set(ROLES)
            or any(row["cells"][name][h]["runs"] != len(EXTRA) for h in ROLES)
        ):
            raise ValueError("inconsistent supplemental evaluation")
        models[name] = {"actor": ACTORS["guide"], "relation": x, "engine": BIN.name}
    archive(
        OUT / "SpireToy-Graph19.zip",
        19,
        OUT,
        EXTRA,
        {k: FOLDER / k for k in models},
        models,
        executable=BIN,
        reviews=("cases.md", "cases.json"),
        scorer=PACKAGE,
        judge_cls=Joy17RewardModel,
    )


if __name__ == "__main__":
    package()
