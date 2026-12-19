"""Export only matched, offline, verified actors."""

import json
from pathlib import Path

from g10_release import archive
from g16_eval import DEST, verify
from g16_matched import EVAL, KEY, NAME, receipt, relation
from g16_overlap import PACKAGE, check
from g16_run import ARMS, BIN, EXTRA, OUT, config, lock, protocol
from joyrm.joy17 import Joy17RewardModel


def package():
    check()
    report = json.loads(DEST.read_text())
    checks = json.loads(Path("results/graph16-parity.json").read_text())
    if (
        report["subset_only"]
        or report["train"] != verify()
        or report["plan"] != protocol()
        or not set(checks) == set(ARMS) == set(report["cells"])
    ):
        raise ValueError("incomplete audit")
    models = {
        k: {"actor": actor, "relation": config(k), "engine": BIN.name}
        for k, actor in ARMS.items()
    }
    secondary = json.loads(Path("results/graph16-aligned.json").read_text())
    if (
        secondary["subset_only"]
        or secondary["plan"] != receipt()
        or secondary["cells"]["guide"] != report["cells"]["guide"]
        or set(secondary["parity"]) != {"Ironclad", "Silent"}
    ):
        raise ValueError("missing aligned control")
    models[KEY] = {"actor": NAME, "relation": relation(), "engine": BIN.name}
    archive(
        OUT / "SpireToy-Graph16.zip",
        16,
        OUT,
        EXTRA,
        {**{k: lock(k) for k in ARMS}, KEY: EVAL},
        models,
        executable=BIN,
        scorer=PACKAGE,
        judge_cls=Joy17RewardModel,
    )


if __name__ == "__main__":
    package()
