"""Train with the victory signal enabled from batch one and audit matched starts."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

import g75_policy as ppo
import g86_warm as warm
from g65_ppo import training_rows
from v8_collect import digest

BASE = Path("runs/g115")
ROOT = BASE / "mixed"
original = warm.lock


def sources():
    return original() | {
        str(p): digest(Path(p))
        for p in ("GRAPH115_PLAN.md", "g115_start.py", "g65_ppo.py", "g27_train.py")
    }


def joint(rows, arm, pre):
    if arm != "full" or not pre:
        raise ValueError("unexpected optimizer call")
    return training_rows(rows, arm, False)


def step(net, opt, data, arm):
    with patch.object(ppo, "training_rows", joint):
        info = ppo.step(net, opt, data, arm)
    main = sum(m["won"] for m, _ in data)
    forks = [
        x
        for _, seq in data
        for r in seq
        for b in r.get("branches", [])
        for x in b["streams"]
    ]
    if len(forks) != info["options"]:
        raise ValueError("pretraining requires one continuation per option")
    return dict(
        info,
        reward="(W+J)/2",
        observed=[len(data), main, len(forks), sum(x["won"] for x in forks)],
    )


def compare(a, b):
    if type(a) is not type(b):
        return False
    if torch.is_tensor(a):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(
            compare(x, y) for x, y in zip(a, b, strict=True)
        )
    return a == b


def audit():
    staged = warm.folder(False)
    logs = []
    for folder, lock in [(staged, original()), (ROOT, sources())]:
        meta = json.loads((folder / "complete.json").read_text())
        if meta["sources"] != lock or any(
            digest(folder / p) != v for p, v in meta["files"].items()
        ):
            raise ValueError("unverified source")
        logs.append(
            [json.loads(x) for x in (folder / "train.jsonl").read_text().splitlines()]
        )
    a, b = logs
    if len(a) != warm.PRE or len(b) != warm.PRE or a[0]["source"] != b[0]["source"]:
        raise ValueError("unpaired random starts")
    first = [x["step"] for x, y in zip(a, b, strict=True) if x["source"] != y["source"]]
    total = list(map(sum, zip(*(r["observed"] for r in b), strict=True)))
    net_a, opt_a = torch.load(staged / "resume.pt", weights_only=True)
    net_b, opt_b = torch.load(ROOT / "resume.pt", weights_only=True)
    return {
        "sources": sources(),
        "files": {str(p): digest(p) for f in (staged, ROOT) for p in f.glob("*.json*")},
        "observed": total,
        "steps": [sum(t["steps"] for t in rows) for rows in logs],
        "maxerr": max(t["maxerr"] for t in b),
        "different_inputs": first,
        "tensors": len(net_a),
        "same_parameters": compare(net_a, net_b),
        "same_optimizer": compare(opt_a, opt_b),
        "same_outcomes": all(
            x["outcomes"] == y["outcomes"] for x, y in zip(a, b, strict=True)
        ),
    }


if __name__ == "__main__":
    with (
        patch.object(torch, "load", side_effect=AssertionError("external weights")),
        patch.multiple(warm, folder=lambda _: ROOT, step=step, lock=sources),
    ):
        warm.warm(False, int(sys.argv[1]))
    record = audit()
    Path("results/graph115-start.json").write_text(warm.encode(record) + "\n")
    print(record)
