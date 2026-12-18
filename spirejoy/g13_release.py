"""Validate both training protocols and verify one replay per role and policy."""

import json

from g9_collect import digest
from g10_release import archive
from g13_eval import DEST, verify
from g13_late import ACTOR, relation, setup
from g13_late import DEST as LATE
from g13_late import KEY as LATE_KEY
from g13_matched import KEY, manifest, matched
from g13_run import ARMS, BIN, OUT, TEST, config, lock, protocol
from joy16_rewards import PACKAGE

BUNDLE = OUT / "SpireToy-Graph13.zip"


def package():
    train, reward = verify()
    report = json.loads(DEST.read_text())
    if (
        train != report["train"]
        or reward != digest(PACKAGE)
        or reward != report["reward"]
        or digest(BIN) != report["sim"]
        or report["plan"] != protocol()
        or report["matched"] != manifest()
        or KEY not in report["cells"]
    ):
        raise ValueError("archived artifacts do not match evaluation")
    with matched():
        if set(report["cells"]) != set(ARMS):
            raise ValueError("missing controls")
        paths = {k: lock(k) for k in ARMS}
        models = {
            k: {"actor": actor, "relation": config(k), "engine": BIN.name}
            for k, actor in ARMS.items()
        }
    if setup() != json.loads(LATE.read_text())["setup"]:
        raise ValueError("late intervention differs")
    paths[LATE_KEY] = OUT / LATE_KEY
    models[LATE_KEY] = {"actor": ACTOR, "relation": relation(), "engine": BIN.name}
    archive(
        BUNDLE, 13, OUT, TEST, paths, models, executable=BIN, reviews=("forks.html",)
    )


if __name__ == "__main__":
    package()
