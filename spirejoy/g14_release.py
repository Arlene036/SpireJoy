"""Ship the held-out policies after matching training and evaluation manifests."""

import json
from pathlib import Path

from g9_collect import digest, weights
from g10_release import archive
from g14_dose import EXTRA, manifest, panel, registered
from g14_eval import DEST, verify
from g14_refine import verify as check_training
from g14_run import ARMS, BIN, OUT, TEST, config, lock, protocol
from joy16_rewards import PACKAGE

BUNDLE = OUT / "SpireToy-Graph14.zip"


def package():
    report = json.loads(DEST.read_text())
    if (
        report["plan"] != protocol()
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
    extra = json.loads(Path("results/graph14-dose.json").read_text())
    if (
        extra["train"] != check_training()
        or extra["plan"] != manifest()
        or not set(EXTRA) <= extra["cells"].keys()
    ):
        raise ValueError("exploratory dose differs")
    with registered():
        for k, actor in EXTRA.items():
            paths[k], r, _ = panel(k)
            models[k] = {"actor": actor, "relation": r, "engine": BIN.name}
    archive(
        BUNDLE,
        14,
        OUT,
        TEST,
        paths,
        models,
        executable=BIN,
        reviews=("forks.html",),
    )


if __name__ == "__main__":
    package()
