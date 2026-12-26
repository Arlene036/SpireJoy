"""Fixed draft estimator, alternate combat labels and a pure win control."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g44_data import jobs
from g44_train import values
from g45_train import dataset, fit
from g46_data import OLD, OUT, file, lock
from v8_collect import digest

STUDIES = {
    "replay": ("old", "direct"),
    "swap": ("new", "direct"),
    "blind": ("new", "blind"),
    "blend": ("blend", "direct"),
    "win": ("win", "direct"),
}


def paired(tag):
    tasks = jobs(tag)
    root = OUT / tag
    if json.loads((root / "source.json").read_text()) != lock(tag) or json.loads(
        (root / "complete.json").read_text()
    ) != {str(file(t)): digest(file(t)) for t in tasks}:
        raise ValueError("incorrect collection")
    rows, info = dataset(tag, "draft")
    if [r["case"] for r in rows] != list(range(len(tasks))):
        raise ValueError("missing or duplicated menu")
    for task, r in zip(tasks, rows, strict=True):
        step = json.loads(file(task).read_text())
        if step["index"] != r["index"] or step["old"][:4] != r["returns"]:
            raise ValueError("mismatched replay")
        for k in ("old", "new"):
            arr = np.asarray(step[k], dtype=np.float64)
            if (
                arr.shape != (4 if tag == "train" else 8, r["n_classes"], 4)
                or not np.isfinite(arr).all()
            ):
                raise ValueError("partial actions")
            r[k] = arr
    return rows, {
        **info,
        "paired": digest(root / "complete.json"),
        "collector": digest(root / "source.json"),
        "content_hash": digest(OLD / "content.json"),
        "new_wins": sum(int(x["new"][:, :, 0].sum()) for x in rows),
    }


def targets(row, mode):
    a, b = (row[k][:4] for k in ("old", "new"))
    if mode == "blend":
        # Clip progress in each arm before averaging to preserve mean utility.
        out = (np.minimum(a, [1, 1, 10, 2]) + np.minimum(b, [1, 1, 10, 2])) / 2
        if not np.allclose(
            values({**row, "returns": out}),
            0.5 * (values({**row, "returns": a}) + values({**row, "returns": b})),
        ):
            raise ValueError("mixture changed utility")
        return out
    if mode == "win":
        return b * np.array([1, 0, 0, 0])
    if mode not in ("old", "new"):
        raise ValueError("unknown target")
    return a if mode == "old" else b


def train(tag):
    if tag not in ("pilot", "train"):
        raise ValueError("held out")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = OUT / "heads" if tag == "train" else OUT / "pilot_heads"
    rows, info = paired(tag)
    for arm, (mode, name) in STUDIES.items():
        dest = root / arm
        fit(name, [{**r, "returns": targets(r, mode)} for r in rows], info, dest)
        path = dest / name / "training.json"
        rec = json.loads(path.read_text())
        rec["files"]["g46_train.py"] = digest(Path("g46_train.py"))
        rec["study"] = arm
        path.write_text(encode(rec))
        if (
            arm == "replay"
            and tag == "train"
            and rec["model"] != digest(OLD / "direct/model.json")
        ):
            raise ValueError("old training could not be reproduced")
        if (
            mode == "win"
            and not info["new_wins"]
            and (
                rec["pairs"]
                or any(json.loads((dest / name / "model.json").read_text())["out"])
            )
        ):
            raise ValueError("zero-label baseline changed")


if __name__ == "__main__":
    train(sys.argv[1])
