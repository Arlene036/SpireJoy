"""Read-only tests of the strict two-stage model. Cross exports and change graph strength."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g35_eval import METRICS
from g35_graph import play, selected
from g35_report import cell, load_vocab
from g35_strict import MODELS as PREVIOUS
from g36_design import OUT, TEST
from g36_eval import POLICIES as MODELS
from g36_eval import lock, read
from g36_report import save
from v8_collect import digest

SUBSET = TEST[:128] + TEST[500:628]
CROSS = {
    "build_only": ("joint", "pre", 1),
    "combat_only": ("pre", "joint", 1),
    "off": ("joint", "joint", 0),
    "boost": ("joint", "joint", 4),
}


def setup(folder, k):
    b, c, weight = CROSS[k]
    for key, tower in ((b, "build"), (c, "combat")):
        file = tower + ".e2ew"
        copyfile(MODELS[key] / file, folder / file)
    src = MODELS[b] / "edges.json"
    if weight == 0:
        copyfile(MODELS[b] / "off.json", folder / "edges.json")
    elif weight == 1:
        copyfile(src, folder / "edges.json")
    else:
        x = json.loads(src.read_text())
        x["coefficients"] = [v * weight for v in x["coefficients"]]
        (folder / "edges.json").write_text(encode(x))
    actual = identity(folder)
    if (
        actual["build"] != identity(MODELS[b])["build"]
        or actual["combat"] != identity(MODELS[c])["combat"]
    ):
        raise ValueError("incorrect exchange")
    return actual


def main(workers):
    initial = json.loads(Path("results/graph35-fresh.json").read_text())
    if initial["models"]["victory"] != identity(PREVIOUS["victory"]) or lock("joint")[
        "model"
    ] != identity(MODELS["joint"]):
        raise ValueError("changed stage")
    vocab = load_vocab()
    samples = {
        k: {h: [r for r in rs if r["opening"] in SUBSET] for h, rs in read(k).items()}
        for k in ("pre", "joint")
    }
    inputs = {"victory": identity(PREVIOUS["victory"])}
    with ThreadPoolExecutor(workers) as pool:
        samples["victory"] = {
            h: list(pool.map(play, [(PREVIOUS["victory"], h, s) for s in SUBSET]))
            for h in HEROES
        }
        for k in CROSS:
            with TemporaryDirectory(dir=OUT) as tmp:
                path = Path(tmp)
                inputs[k] = setup(path, k)
                samples[k] = {
                    h: list(pool.map(play, [(path, h, s) for s in SUBSET]))
                    for h in HEROES
                }
                print(k, flush=True)
    cells = {k: {h: cell(v[h], vocab) for h in HEROES} for k, v in samples.items()}
    data = {}
    for k, v in samples.items():
        ref = "joint" if k in ("off", "boost") else "pre"
        if k == ref:
            continue
        data[k] = {}
        for h, rows in v.items():
            other = samples[ref][h]
            data[k][h] = {
                "vs": ref,
                "different": sum(
                    selected(x) != selected(y) for x, y in zip(rows, other, strict=True)
                ),
                "delta": contrast(rows, other, METRICS),
            }
    save(
        "-exchange",
        {
            "n": len(SUBSET),
            "source": digest(Path(__file__)),
            "models": inputs,
            "cells": cells,
            "tests": data,
        },
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
