"""Verify initialization, ordinary PPO update stream, teacher sources and held-out splits."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import g97_report as parent
from g26_eval import HEROES, encode, identity
from g98_play import home as prior
from g98_report import lineage
from g98_stages import PATHS
from g102_schedule import schedule
from g103_report import roots
from g105_signal import analyze
from g106_bank import ARCHIVE, HOLD, manifest
from g106_proof import inventory
from g106_train import REPLAY, SIZE
from g106_train import sources as ordinary
from g109_bank import INDEX, read
from g109_play import CELLS, TEST, home
from g109_train import sources
from v8_collect import digest

RESULT = Path("results/graph109-training.json")


def directory(k):
    return home(k) if k in CELLS else prior(k)


def check_batches(log, standard, exclude):
    total = Counter()
    for b, c in zip(log, standard, strict=True):
        if b["step"] == 129 and b["source"] != c["source"]:
            raise ValueError("different initial update")
        for x, y in zip(b["paired"], c["paired"], strict=True):
            if x[:5] + x[6:] != y[:5] + y[6:] or x[1] in exclude:
                raise ValueError("changed schedule or held start")
        u = b["transfer"]
        if not any(u["shared_delta"].values()) or u["copies"]["mismatch"]:
            raise ValueError("shared weights or inputs")
        t = u["practice106"]
        if (
            any(
                t[field] != c["transfer"]["practice106"][field]
                for field in ("clear", "defeat", "unique", "pool_sizes")
            )
            or t["updates"] != REPLAY
            or t["defeat"] + t["clear"] != REPLAY * SIZE
            or not 0 <= t["loss"] < 100
            or len(t["pool_sizes"]) != 4
        ):
            raise ValueError("changed replay budget")
        total.update(
            {v: t[v] for v in ("updates", "clear", "defeat", "unique", "loss")}
        )
    return total


def study():
    check = parent.extension

    def extension(k, _):
        if k == "control":
            with patch.multiple(parent, home=lambda _: home(k), sources=ordinary):
                return check("full", schedule("full"))
        with patch.object(parent, "sources", sources):
            return check(k, schedule("full"))

    with patch.multiple(
        parent, home=directory, TEST=TEST, NEW=CELLS, extension=extension
    ):
        results = parent.verify_training()
    weights = {k: identity(v) for k, v in PATHS.items()}
    if (
        weights["start"] != results["practice"]["weights"]["0"]
        or weights["joy64"] != results["practice"]["weights"]["64"]
        or weights["win64"] != results["binary"]["weights"]["64"]
    ):
        raise ValueError("initialization drift")
    origin = lineage(weights)
    bank, valid = manifest(False), manifest(True)
    exclude = set(TEST) | {m["opening"] for m in valid}
    if (
        len(exclude) != len(TEST) + len(valid)
        or exclude.intersection(m["opening"] for m in bank)
        or {r["stream"] for r in bank}.intersection(r["stream"] for r in valid)
    ):
        raise ValueError("split overlap")
    logs = {
        k: list(
            map(json.loads, (directory(k) / "train.jsonl").read_text().splitlines())
        )
        for k in CELLS
    }
    for k, log in logs.items():
        t = results[k]
        t["replay"] = check_batches(log, logs["control"], exclude)
        if k != "control":
            steps = [b["transfer"]["branch109"] for b in log]
            if any(
                x["exposures"] != 384 or x["steps"] != 24 or not 0 < x["ce"] < 100
                for x in steps
            ):
                raise ValueError("invalid fork schedule")
            t["auxiliary"] = {
                "exposures": sum(x["exposures"] for x in steps),
                "sizes": steps[0]["sizes"],
                "early": mean(x["ce"] for x in steps[:4]),
                "late": mean(x["ce"] for x in steps[-4:]),
            }
        t["combat_roots"] = roots(log)
        t["signal"] = analyze(log, HEROES)
    forks = read()
    if (
        exclude.intersection(r["opening"] for r in forks)
        or results["local"]["auxiliary"]["sizes"]
        != results["full"]["auxiliary"]["sizes"]
    ):
        raise ValueError("fork panel overlap or changed censoring")
    record = {
        "training": results,
        "forks": digest(INDEX),
        "origin": origin,
        "archive": digest(ARCHIVE),
        "held": digest(HOLD),
        "counts": {
            label: {h: inventory(items, h) for h in HEROES}
            for label, items in [("bank", bank), ("held", valid)]
        },
    }
    RESULT.write_text(encode(record) + "\n")


if __name__ == "__main__":
    study()
