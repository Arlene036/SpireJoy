"""Read-only tests of the strict two-stage model. Cross exports and change graph strength."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g35_design import OUT, TEST
from g35_eval import METRICS
from g35_graph import play, selected
from g35_report import cell, load_vocab, save
from g35_strict import MODELS, read
from v8_collect import digest

SUBSET = TEST[:128] + TEST[500:628]
CROSS = {
    "build_only": ("finetune", "pretrain", 1),
    "combat_only": ("pretrain", "finetune", 1),
    "off": ("finetune", "finetune", 0),
    "boost": ("finetune", "finetune", 4),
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
    if initial["models"] != {k: identity(p) for k, p in MODELS.items()}:
        raise ValueError("changed stage")
    vocab = load_vocab()
    samples = {
        k: {h: [r for r in rs if r["opening"] in SUBSET] for h, rs in read(k).items()}
        for k in ("pretrain", "finetune")
    }
    inputs = {}
    with ThreadPoolExecutor(workers) as pool:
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
        ref = "finetune" if k in ("off", "boost") else "pretrain"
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
