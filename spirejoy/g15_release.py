"""Ship the held-out policies after matching training and evaluation manifests."""

import json

from g9_collect import digest, weights
from g10_release import archive
from g15_eval import DEST, verify
from g15_run import ARMS, BIN, EXTRA, OUT, config, lock, protocol
from joy17_rewards import PACKAGE
from joyrm.joy17 import Joy17RewardModel

BUNDLE = OUT / "SpireToy-Graph15.zip"


def package():
    report = json.loads(DEST.read_text())
    if (
        report["subset_only"]
        or report["plan"] != protocol()
        or report["reward"] != digest(PACKAGE)
        or report["train"] != verify()
        or set(report["cells"]) != set(ARMS)
    ):
        raise ValueError("artifacts do not match evaluation")
    for k, v in report["train"].items():
        if v["actors"] != list(map(digest, weights(ARMS[k]))):
            raise ValueError("trained actor changed")
    models = {
        k: {"actor": actor, "relation": config(k), "engine": BIN.name}
        for k, actor in ARMS.items()
    }
    paths = {k: lock(k) for k in ARMS}
    archive(
        BUNDLE,
        15,
        OUT,
        EXTRA,
        paths,
        models,
        executable=BIN,
        scorer=PACKAGE,
        judge_cls=Joy17RewardModel,
    )


if __name__ == "__main__":
    package()
