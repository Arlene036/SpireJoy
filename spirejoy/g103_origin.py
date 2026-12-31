"""Recreate the first batch from random parameters and perturb only terminal labels."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import g86_warm as pre
from g26_eval import encode
from v8_collect import digest


def change(data, field):
    """Perturb one side of each episode pair and alternate legal options without changing actions."""

    def flip(d):
        modified = dict(d)
        modified[field] = 1 - d[field]
        if "streams" in d:
            modified["streams"] = list(map(flip, d["streams"]))
        return modified

    return [
        (
            flip(m) if i % 2 == 0 else m,
            [
                dict(
                    r,
                    branches=[
                        flip(x) if j % 2 == 0 else x
                        for j, x in enumerate(r["branches"])
                    ],
                )
                if "branches" in r
                else r
                for r in seq
            ],
        )
        for i, (m, seq) in enumerate(data)
    ]


def run(n=2):
    first, second = map(
        json.loads, (pre.folder(False) / "train.jsonl").read_text().splitlines()[:2]
    )
    with (
        TemporaryDirectory(dir="runs/g103") as dst,
        patch.object(torch, "load", side_effect=AssertionError("external weights")),
        ThreadPoolExecutor(n) as pool,
    ):
        folder = Path(dst)
        net, _ = pre.fresh()
        net.warm = True
        plan = pre.curriculum("full")
        if net.export(folder) != first["source"]:
            raise ValueError("not scratch")
        data = list(pool.map(pre.collect, pre.tasks("full", folder, plan, 0)))

        def update(rows):
            net, opt = pre.fresh()
            net.warm = True
            result = pre.step(net, opt, rows, "full")
            if result["steps"] != 2 or result["reward"] != "J/2":
                raise ValueError("unexpected PPO")
            return net.export(folder), {
                k: x.clone() for k, x in net.state_dict().items()
            }

        initial, params = update(data)
        if initial != second["source"]:
            raise ValueError("first update differs from record")
        differences = {}
        for field in ("won", "joy"):
            hashes, recomputed = update(change(data, field))
            differences[field] = sum(
                not torch.equal(v, recomputed[k]) for k, v in params.items()
            )
            if (field == "won") != (initial == hashes) or (field == "won") != (
                differences[field] == 0
            ):
                raise ValueError("failed isolation")
        control, opt = pre.fresh()
        control.warm = True
        win_update = pre.step(control, opt, change(data, "won"), "win")
        if not win_update["steps"] or control.export(folder) == first["source"]:
            raise ValueError("intervention too weak")
    out = {
        "positive_control_steps": win_update["steps"],
        "source": digest(Path(__file__)),
        "warmup": pre.lock(),
        "records": digest(pre.folder(False) / "train.jsonl"),
        "n": len(data),
        "options": sum(len(r.get("branches", ())) for _, seq in data for r in seq),
        "tensors": len(params),
        "changes": differences,
        "start": first["source"],
        "after": initial,
    }
    Path("results/graph103-origin.json").write_text(encode(out) + "\n")
    print(differences)


if __name__ == "__main__":
    run()
