"""Run both stages with an empty directory and no prior policy or Adam files.

Only the simulator build, game feature tables and fixed graph are prerequisites.
The check command compares exported digests after training has finished.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from g26_eval import HEROES, encode
from g26_train import checkpoint
from g65_policy import FRESH
from g65_schedule import tasks as pre_tasks
from g74_mix import BIN as PRE_BIN
from g75_collect import collect
from g75_policy import step
from g79_policy import update
from g79_schedule import PAIRS, tasks
from g80_collect import rollout
from g80_play import BASE, KEYS, PRE, STEPS
from g80_safe import BIN
from g80_train import SAVES, birth
from v8_collect import digest


def schedule():
    out = []
    for i in range(STEPS):
        if i < PRE:
            batch = [
                [h, FRESH + 8 * i + u, "new", [], "1,2" if u in (1, 3, 5) else "10"]
                for h in HEROES
                for u in range(8)
            ]
        else:
            batch = [
                [h, 198100000 + 16 * (i - PRE) + 8 * j + u, k, [], sweep]
                for j, h in enumerate(HEROES)
                for u, (k, sweep) in enumerate(PAIRS)
            ]
        out.append(batch)
    return out


def run(arm, workers, dest):
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = schedule()
    first = "win" if arm == "win" else "full"
    net = birth(arm)
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    current = dest / "current"
    metadata = {
        "actor": arm,
        "code": digest(Path(__file__)),
        "runner": digest(BIN),
        "pre_runner": digest(PRE_BIN),
        "weights": {"0": checkpoint(net, dest / "step0")},
    }
    with ThreadPoolExecutor(workers) as pool, (dest / "history.jsonl").open("x") as f:
        for i in range(STEPS):
            net.warm = i < PRE
            if i == PRE:
                anchor = deepcopy(net).eval().requires_grad_(False)
            source = net.export(current)
            if net.warm:
                data = list(pool.map(collect, pre_tasks(first, current, plan, i)))
                stats = step(net, opt, data, first)
            else:
                data = list(
                    pool.map(
                        rollout,
                        [
                            (*t[:-2], "safe", "unit")
                            for t in tasks(first, current, plan, i)
                        ],
                    )
                )
                stats = update(net, opt, data, arm, anchor)
            if stats["maxerr"] > 5e-4:
                raise ValueError("sampler mismatch")
            print(
                encode(
                    {
                        "step": i + 1,
                        "source": source,
                        "steps": stats["steps"],
                        "reward": stats["reward"],
                    }
                ),
                file=f,
                flush=True,
            )
            if i + 1 in SAVES:
                metadata["weights"][str(i + 1)] = checkpoint(net, dest / f"step{i + 1}")
            print(arm, i + 1, stats["reward"], stats["steps"], flush=True)
    metadata["log"] = digest(dest / "history.jsonl")
    (dest / "complete.json").write_text(encode(metadata))


def compare(arm, dest):
    original = BASE / arm
    report = json.loads((dest / "complete.json").read_text())
    records = list(map(json.loads, (dest / "history.jsonl").read_text().splitlines()))
    reference = list(
        map(json.loads, (original / "train.jsonl").read_text().splitlines())
    )
    if (
        report["actor"] != arm
        or report["code"] != digest(Path(__file__))
        or report["runner"] != digest(BIN)
        or report["pre_runner"] != digest(PRE_BIN)
        or report["log"] != digest(dest / "history.jsonl")
        or len(records) != STEPS
        or report["weights"]
        != json.loads((original / "training.json").read_text())["weights"]
        or any(
            r != {k: t[k] for k in r} for r, t in zip(records, reference, strict=True)
        )
    ):
        raise ValueError("training did not reproduce")
    return dict(report, matched_batches=STEPS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=KEYS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dest", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    target = args.dest or BASE / ("fresh-" + args.arm)
    if args.check:
        print(encode(compare(args.arm, target)))
    else:
        with patch.object(
            torch, "load", side_effect=AssertionError("unexpected checkpoint read")
        ):
            run(args.arm, args.workers, target)
