"""Apply frozen policy, action opportunity and fixed-menu diagnostics to the new arms."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

import g125_held as held
import g125_opportunity as opportunity
import g127_play as play
from g26_eval import encode
from g120_train import replay
from g126_collect import entries
from v8_collect import digest

previous = held.metrics


def metrics(r, p):
    cells, changes = previous(r, p)
    y = held.survival(r["results"]).mean(0)
    joy = r["results"][:, :, held.FIELDS.index("J")].mean(0)
    for a, b in (("joint", "legacy"), ("joint0", "legacy0"), ("survival", "legacy")):
        v = p[a] - p[b]
        prefix = a + "-" + b + "/"
        cells[prefix + "flip"] = float(p[a].argmax() != p[b].argmax())
        cells[prefix + "tv"] = float(abs(v).sum() / 2)
        cells[prefix + "survival"] = float(v @ y)
        cells[prefix + "joy"] = float(v @ joy)
    return cells, changes


def fixed():
    # The historical panels use earlier actors. Only the menu and outcomes are fixed.
    forbidden = (
        {t["opening"] for t in entries("train")}
        | set(play.prev.TEST)
        | set(play.prev.prev.TEST)
    )
    with patch.multiple(
        held,
        SEEDS=list(forbidden),
        TEST=play.TEST,
        ACTORS=("parent", "legacy", *play.NEW),
        metrics=metrics,
        folder=play.folder,
        ARMS=play.ARMS,
        replay=lambda net, data, _: replay(net, data, False),
    ):
        result = held.report()
    result["adapter"] = digest(Path(__file__))
    return result


def scope():
    return patch.multiple(
        opportunity, settings=play.settings, read=play.read, file=play.file
    )


def opportunities(n):
    with scope(), ProcessPoolExecutor(n) as pool:
        results = {
            k: opportunity.report(k, pool) for k in ("parent", "legacy", *play.NEW)
        }
    results["code"] = {
        f: digest(Path(f))
        for f in (
            "g127_grade.py",
            "g125_opportunity.py",
            "g124_opportunity.py",
            "g127_play.py",
        )
    }
    return results


if __name__ == "__mp_main__":
    scope().start()
elif __name__ == "__main__":
    torch.set_num_threads(1)
    Path("results/graph127-held.json").write_text(encode(fixed()) + "\n")
    Path("results/graph127-opportunity.json").write_text(
        encode(opportunities(int(sys.argv[1]))) + "\n"
    )
