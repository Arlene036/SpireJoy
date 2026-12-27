"""Validate Rust sampling against PyTorch, including the split draft path."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g53_screen import execute
from g56_policy import offset
from g57_validate import check
from g59_audit import DRAFT, PPO, model
from g59_play import ARMS, folder, settings, stamp
from g59_policy import BASE
from v8_collect import digest
from v9_data import decode

CHECK = range(158700000, 158700006)


def sample(k, h, s):
    with TemporaryDirectory() as temp:
        file = Path(temp) / "steps"
        cmd, env = settings(k, h, s, False)
        if cmd[5] != "cal":
            raise ValueError("requires sampled policies")
        cmd[5:7] = ["trace-cal", file]
        g = json.loads(execute(cmd, env).stdout)
        combat = {b[0]: b[5] for b in g["probes51"]}
        draft = {b[0]: b[4] for b in g["kg"]}
        for row in decode(file):
            if row["n_classes"] < 2:
                continue
            idx = row["index"]
            if row["is_combat"]:
                edges = np.zeros((row["n_classes"], 10), np.float32)
                edges[:, 0] = offset(combat.pop(idx))
                row["edge"] = edges
                group = "combat"
            elif row["dtype"] == 10:
                row["edge"] = draft[idx]
                group = "draft"
            else:
                group = "other"
            yield group, row
        if combat:
            raise ValueError("unverified combat offsets")


def verify(k):
    cfg = ARMS[k]
    net = model(k)
    head = net
    if cfg.draft:
        head, net = net, model("base")
    groups = {"combat": [], "other": [], "draft": []}
    for h in HEROES:
        for s in CHECK:
            for tag, row in sample(k, h, s):
                groups[tag].append(row)
    return {
        "stamp": stamp(k),
        "model": digest(folder(cfg) / "scratch.pt"),
        "adapter": digest(BASE / cfg.draft / "scratch.pt") if cfg.draft else None,
        "groups": {
            tag: check(head if tag == "draft" else net, rows)
            for tag, rows in groups.items()
        },
    }


def main():
    torch.set_num_threads(1)
    out = {}
    for k in ("base", *DRAFT, *PPO):
        out[k] = verify(k)
        print(
            k, max(x["log_prob_error"] for x in out[k]["groups"].values()), flush=True
        )
    Path("results/graph59-validate.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
