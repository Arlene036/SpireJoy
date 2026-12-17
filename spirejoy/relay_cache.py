"""Verified on-policy tensors for an update after both towers have changed.

Only read completed atomic archives. Each archive has exactly one natural run.
Recheck the observation, legal scores, sampling stream and terminal boundary.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from axis_rollout import OPENINGS, PARENT, SOURCES, actors
from axis_rollout import ROOT as ROLLOUT
from loom_cache import encode
from prism_cache import verify_draws
from prism_collect import BINARY
from switch_fit import restore
from v9_collect import ROLES, digest, read
from v9_data import decode

ROOT = Path("runs/relay")


def model_for(label):
    import torch

    actors(label)
    model = restore()[0]
    state = torch.load(
        PARENT / label / "joint.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state["model"])
    return model.eval()


def paths(label, role, s):
    if label not in SOURCES or role not in ROLES or s not in OPENINGS:
        raise ValueError("outside online training split")
    src = ROLLOUT / ("next-" + label) / (role + "-" + str(s) + ".gz")
    return (src, src.with_suffix(".bin"), src.with_suffix(".bin.h")), ROOT / label / (
        src.stem + ".npz"
    )


def manifest(label):
    expected = ["train", *map(digest, [BINARY, *actors(label)]), list(OPENINGS)]
    actual = json.loads((ROLLOUT / ("next-" + label) / "config.json").read_text())
    if actual != expected:
        raise ValueError("invalid behavior")
    return [
        *expected[1:5],
        digest(Path(__file__)),
        digest(Path("loom_cache.py")),
        digest(PARENT / label / "joint.pt"),
    ]


def cache(model, label, role, s, source):
    files, dest = paths(label, role, s)
    stamp = source + list(map(digest, files))
    if dest.exists():
        with np.load(dest, allow_pickle=False) as d:
            if stamp != d["stamp"].tolist():
                raise ValueError("changed trajectory")
            return len(d["idx"])
    (g,) = read(files[0])
    rows = list(decode(files[1]))
    states = np.memmap(files[2], dtype=[("tower", "<u4"), ("h", "<f4", 256)], mode="r")
    if (
        g["start"]
        or len(rows) != g["end"]
        or len(states) != len(rows)
        or type(g["won"]) is not bool
        or (g["won"] and len(g["bosses"]) != 2)
    ):
        raise ValueError("wrong episode")
    route, temp = verify_draws(role, s, rows, g)
    idx = np.array([r["index"] for r in rows if r["n_classes"] > 1], dtype=int)
    if not len(idx) or not np.array_equal(route == 2, states["tower"]):
        raise ValueError("missing or wrong route")
    data = encode(model, rows, idx)
    if not np.array_equal(data["n"], [rows[i]["n_classes"] for i in idx]):
        raise ValueError("menu size")
    tmp = dest.with_suffix(".part.npz")
    np.savez(
        tmp,
        stamp=stamp,
        idx=idx,
        route=route[idx],
        temp=temp[idx],
        state=states["h"][idx],
        action=np.array([rows[i]["a"] for i in idx]),
        logit=np.concatenate([rows[i]["logits"] for i in idx]),
        **data,
    )
    tmp.replace(dest)
    return len(idx)


def wait_for(path, timeout):
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise FileNotFoundError(path)
        time.sleep(5)


def main():
    import torch

    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=SOURCES)
    cli.add_argument("--timeout", type=int, default=0)
    args = cli.parse_args()
    label = args.label
    torch.set_num_threads(2)
    (ROOT / label).mkdir(parents=True, exist_ok=True)
    wait_for(ROLLOUT / ("next-" + label) / "config.json", args.timeout)
    source = manifest(label)
    model = model_for(label)
    total = 0
    for j, s in enumerate(OPENINGS):
        for role in ROLES:
            wait_for(paths(label, role, s)[0][0], args.timeout)
            total += cache(model, label, role, s, source)
        print(label, j + 1, total, flush=True)


if __name__ == "__main__":
    main()
