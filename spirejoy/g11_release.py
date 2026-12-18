"""Publish a local offline bundle only after fixed-policy replay validation."""

import json

from g9_collect import digest
from g10_release import archive
from g11_eval import DEST, check_training
from g11_run import ARMS, BIN, OUT, TEST, policy, validate
from g11_weight import ACTOR, SCALES, config, lock
from g11_weight import DEST as EXTRA_RESULTS
from joy16_rewards import PACKAGE

BUNDLE = OUT / "SpireToy-Graph11.zip"


def package():
    train, reward = check_training()
    report = json.loads(DEST.read_text())
    if (
        train != report["train"]
        or reward != digest(PACKAGE)
        or reward != report["reward"]
        or digest(BIN) != report["sim"]
        or report["arms"] != ARMS
        or report["plan"]["panel"] != TEST
    ):
        raise ValueError("archived artifacts do not match evaluation")
    paths = {k: validate(k) for k in ARMS}
    models = {
        k: {"actor": actor, "relation": policy(k), "engine": "message10"}
        for k, actor in ARMS.items()
    }
    extra = json.loads(EXTRA_RESULTS.read_text())
    if (
        extra["panel"] != TEST
        or extra["actor"] != ACTOR
        or extra["multipliers"] != SCALES
    ):
        raise ValueError("mismatched frozen adapter panel")
    for k in SCALES:
        paths[k] = lock(k)
        models[k] = {"actor": ACTOR, "relation": config(k), "engine": "message10"}
    archive(BUNDLE, 11, OUT, TEST, paths, models)


if __name__ == "__main__":
    package()
