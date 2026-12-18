"""Publish a local offline bundle only after fixed-policy replay validation."""

import json

import g12_remove
from g9_collect import digest
from g10_release import archive
from g12_boost import GROUP, experiment
from g12_boost import validate as validate_gain
from g12_boost_eval import CHECK
from g12_boost_eval import DEST as GAIN_RESULTS
from g12_eval import DEST, verify
from g12_run import ARMS, BIN, OUT, TEST
from g12_run import config as policy
from g12_run import lock as validate
from g12_weight import ACTOR, SCALES, config, lock
from g12_weight import DEST as EXTRA_RESULTS
from joy16_rewards import PACKAGE

BUNDLE = OUT / "SpireToy-Graph12.zip"


def package():
    train, reward = verify()
    report = json.loads(DEST.read_text())
    if (
        train != report["train"]
        or reward != digest(PACKAGE)
        or reward != report["reward"]
        or digest(BIN) != report["sim"]
        or report["plan"]["arms"] != ARMS
        or report["plan"]["panel"] != TEST
    ):
        raise ValueError("archived artifacts do not match evaluation")
    paths = {k: validate(k) for k in ARMS}
    models = {
        k: {"actor": actor, "relation": policy(k), "engine": BIN.name}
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
        models[k] = {"actor": ACTOR, "relation": config(k), "engine": BIN.name}
    manifest, secondary = validate_gain()
    comparison = json.loads(GAIN_RESULTS.read_text())
    if (
        comparison["train"] != secondary
        or comparison["plan"] != manifest
        or json.loads(CHECK.read_text())["plan"] != manifest
    ):
        raise ValueError("stale increased gain experiment")
    with experiment():
        for k, actor in GROUP.items():
            paths[k] = validate(k)
            models[k] = {"actor": actor, "relation": policy(k), "engine": BIN.name}
    if json.loads(g12_remove.DEST.read_text())["lock"] != g12_remove.setup():
        raise ValueError("stale graph removal test")
    paths[g12_remove.LABEL] = OUT / g12_remove.LABEL
    models[g12_remove.LABEL] = {
        "actor": g12_remove.ACTOR,
        "relation": g12_remove.head(),
        "engine": BIN.name,
    }
    archive(BUNDLE, 12, OUT, TEST, paths, models, executable=BIN)


if __name__ == "__main__":
    package()
