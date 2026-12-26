"""Post hoc acceptance controls. Only training menus determine the common take rate."""

import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, STREAM, encode
from g28_eval import contrast
from g33_fixed import prob
from g34_eval import measurements
from g35_eval import timing
from g46_play import OLD, actor
from g46_train import paired
from g47_eval import ORIGINAL, OUT, REPLICATION, lock, read
from g47_fixed import policies
from g47_gate_audit import matched
from g47_play import BIN, config, module_paths
from joyrm.scratch27 import evaluate
from v8_collect import digest

SCALES = {"flat": 0, "matched": 1, "sharp": 8}
METRICS = (
    "act1",
    "act2",
    "won",
    "high",
    "floor",
    "complete_j",
    "skip_fraction",
    "size",
)
BASE = "joint47"
FOLDER = OUT / "calibration"


def affine(head, scale, offset):
    # Encode a constant through one extra SiLU unit with input 1.
    return {
        **head,
        "w": [*head["w"], [0.0] * len(head["w"][0])],
        "b": [*head["b"], 1.0],
        "out": [*[v * scale for v in head["out"]], offset * (1 + math.exp(-1))],
    }


def fit():
    rows, info = paired("train")
    pred = policies(rows, ["rank47", "draft47"])
    obs = []
    for r, x, y in zip(rows, pred["rank47"], pred["draft47"], strict=True):
        k = r["cls_kind"]
        if (k == 18).sum() != 1:
            continue
        p, q = prob(x), prob(y)
        obs.append(
            {
                "old_take": p[k == 17].sum(),
                "new_take": q[k == 17].sum(),
                "active_mass": p[(k == 17) | (k == 18)].sum(),
                "rank_advantage": 0.0,
            }
        )
    base = json.loads((OUT / "gate/model.json").read_text())
    meta = {"paired": info["paired"], "menus": len(obs)}
    FOLDER.mkdir(exist_ok=True)
    for name, s in SCALES.items():
        v = matched(obs, s)
        path = FOLDER / (name + ".json")
        path.write_text(encode(affine(base, s, v["offset"])))
        meta[name] = {
            "scale": s,
            "offset": v["offset"],
            "take": v["take"],
            "model": digest(path),
        }
    return meta


def run(job):
    name, h, start = job
    b, d, t, c = actor("paired46")
    cfg = config(BASE)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")}
    env.update(
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(d / "edges.json"),
        SPIRE_STATIC45=str(OLD / "content.json"),
        SPIRE_SPLIT47=cfg["mode"],
        SPIRE_TEMP47=str(cfg["temperature"]),
        SPIRE_GAIN47=str(cfg["gain"]),
        VECLIB_MAXIMUM_THREADS="1",
    )
    if c:
        env["SPIRE_CHOICE44"] = str(c)
    for key, folder in module_paths(BASE).items():
        env["SPIRE_" + key.upper() + ("45" if key in {"turn", "draft"} else "47")] = (
            str(folder / "model.json")
        )
    if name != BASE:
        env["SPIRE_GATE47"] = str(FOLDER / (name + ".json"))
    g = json.loads(
        subprocess.check_output(
            [
                BIN,
                b / "build.e2ew",
                t / "combat.e2ew",
                h,
                str(start),
                "cal",
                "-",
                "--draft",
                d / "build.e2ew",
            ],
            env=env,
            timeout=180,
        )
    )
    if "cap" in g:
        raise ValueError("incomplete rollout")
    r = {
        "hero": h,
        "opening": start,
        "stream": STREAM,
        "floor": g["floor"],
        "steps": g["end"],
        "cap": 0,
        **evaluate(g),
    }
    return summary({**measurements(h, r, g), **timing(g)})


def summary(r):
    return {k: r[k] for k in ("opening", *METRICS)}


def evaluate_all(workers):
    if ORIGINAL:
        raise ValueError("calibration uses only replication openings")
    torch.set_num_threads(1)
    header = lock(BASE)
    fitted = fit()
    data = {BASE: {h: [summary(x) for x in rows] for h, rows in read(BASE).items()}}
    for h in HEROES:
        for r in data[BASE][h][::125]:
            if run((BASE, h, r["opening"])) != r:
                raise ValueError("base path differs")
    print(fitted, flush=True)
    with ThreadPoolExecutor(workers) as p:
        for name in SCALES:
            data[name] = {}
            for h in HEROES:
                rows = list(p.map(run, [(name, h, x) for x in REPLICATION]))
                data[name][h] = rows
                print(name, h, sum(r["act1"] for r in rows), flush=True)
    if lock(BASE) != header or any(
        digest(FOLDER / (k + ".json")) != fitted[k]["model"] for k in SCALES
    ):
        raise ValueError("changed readouts")
    raw = FOLDER / "outcomes.json"
    raw.write_text(encode(data))
    report = {
        "fit": fitted,
        "reference": header["model"],
        "runner": header["runner"],
        "code": {
            k: digest(Path(k))
            for k in ("g47_calibrate.py", "g47_gate_audit.py", "g47_fixed.py")
        },
        "outcomes": digest(raw),
        "means": {
            k: {
                h: {m: float(np.mean([r[m] for r in rows])) for m in METRICS}
                for h, rows in arm.items()
            }
            for k, arm in data.items()
        },
        "paired": {
            a + "-" + b: {h: contrast(data[a][h], data[b][h], METRICS) for h in HEROES}
            for a, b in [
                ("matched", "flat"),
                ("sharp", "flat"),
                ("flat", BASE),
                ("matched", BASE),
                ("sharp", BASE),
            ]
        },
    }
    Path("results/graph47-calibration.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    evaluate_all(int(sys.argv[1]))
