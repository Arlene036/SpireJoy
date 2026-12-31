"""Joint updates 177–200 from a verified scratch checkpoint, with matched auxiliary budgets."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

import g89_collect
import g110_train as base
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g83_policy import audit
from g88_bank import load
from g89_collect import rollout, tasks
from g89_policy import joint
from g97_joint import keep
from g106_train import Replay
from g111_rescue import mixed
from g111_train import schedule
from g116_play import home
from g117_encounters import BASE, TEST, path
from g117_objective import pools, transfer, verify
from v8_collect import digest

SCALE = {"imitate": 0.0, "rescue": 2.0}
PARENT = home("control") / "step176"


def training_digest():
    files = sorted((BASE / "train").glob("*.json"))
    if not files:
        raise ValueError("no combat data")
    return sha256(encode([(f.name, digest(f)) for f in files]).encode()).hexdigest()


def origins():
    return {
        str(f): digest(f)
        for f in (
            Path("GRAPH117_PLAN.md"),
            Path("g117_train.py"),
            Path("g117_replay.py"),
            Path("g117_encounters.py"),
            Path("g117_objective.py"),
            Path("g110_train.py"),
            Path("g111_train.py"),
            Path("g111_rescue.py"),
            Path("g89_collect.py"),
            Path("g89_policy.py"),
            Path("g92_policy.py"),
            Path("g106_train.py"),
            PARENT / "scratch.pt",
            PARENT.parent / "complete.json",
            Path("results/graph116-training.json"),
            path("train"),
            BASE / "train/signature",
        )
    }


def plan():
    values = schedule("local")
    for i, group in enumerate(values[104:]):
        for j, x in enumerate(group):
            if not x[3]:
                x[1] = 281500000 + 16 * i + j
        if len(group) != 16 or set(TEST).intersection(x[1] for x in group):
            raise ValueError("invalid training origins")
    return values


def jobs(current, values, i):
    return [
        (*t[:3], 117450000 + 32 * i + j, *t[4:])
        for j, t in enumerate(tasks("full", current, values, i))
    ]


def sampler(*args, **kwargs):
    c, e = base.configured(*args, **kwargs)
    base.configure(c, e, "long")
    base.original_route(e, "full")
    return c, e


def train(k, n):
    scale = SCALE[k]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = origins()
    logs = training_digest()
    parent = json.loads((PARENT.parent / "complete.json").read_text())
    if (
        identity(PARENT) != parent["weights"]
        or digest(PARENT / "scratch.pt") != parent["tensor"]
        or parent["weights"]
        != json.loads(Path("results/graph116-training.json").read_text())["training"][
            "control"
        ]["weights"]
    ):
        raise ValueError("changed scratch parent")
    net = read_net(PARENT).train()
    anchor = deepcopy(net).eval().requires_grad_(False)
    tutor = base.Tutor(net)
    tutor.scale = scale
    tutor.pool = pools()
    sizes = [len(v) for v in tutor.pool]
    err = verify(anchor, tutor.pool[2:])
    print(k, sizes, err, flush=True)
    opt = torch.optim.Adam(
        (p for p in net.parameters() if p.requires_grad), lr=0.00035, eps=1e-6
    )
    values = plan()
    records = load()
    root = BASE / k
    root.mkdir(exist_ok=False)
    current = root / "current"
    if net.export(current) != identity(PARENT):
        raise ValueError("different initialization")
    memory = {}
    with (
        patch.object(g89_collect, "configured", sampler),
        patch.object(g89_collect, "evaluate", mixed),
        patch.object(Replay, "learn", transfer),
        patch.object(
            torch, "load", side_effect=AssertionError("unexpected weight input")
        ),
        ThreadPoolExecutor(n) as pool,
        (root / "train.jsonl").open("x") as out,
    ):
        for i in range(104, 128):
            start = net.export(current)
            data = list(pool.map(rollout, jobs(current, values, i)))
            menus = audit(data)
            result = joint(net, opt, keep(data), anchor, memory, i, "full", records)
            fixed = sum(
                "branches" in r and r["dtype"] in (9, 15) for _, rs in data for r in rs
            )
            if (
                result["sweeps"] + fixed != sum(c["menus"] for c in menus.values())
                or not result["steps"]
                or result["maxerr"] > 5e-4
            ):
                raise ValueError("missing decisions or policy mismatch")
            result.update(
                step=i + 73,
                source=start,
                rule="(W+.90K+.10J)/2",
                all_forks=menus,
                transfer=tutor.learn(data, i),
                fixed_forks=fixed,
                paired=[
                    [
                        m["hero"],
                        m["opening"],
                        m["stream"],
                        m["kind"],
                        m["restart"],
                        m["raw"],
                    ]
                    for m, _ in data
                ],
            )
            print(encode(result), file=out, flush=True)
            print(
                k, i + 73, result["maxerr"], result["transfer"]["matched"], flush=True
            )
    final = root / "step200"
    weights = checkpoint(net, final)
    if (
        training_digest() != logs
        or lock != origins()
        or any(weights[x] == identity(PARENT)[x] for x in ("combat", "build"))
    ):
        raise ValueError("invalid final state")
    (root / "complete.json").write_text(
        encode(
            {
                "name": k,
                "scale": scale,
                "source": lock,
                "trials": logs,
                "groups": sizes,
                "teacher_error": err,
                "weights": weights,
                "tensor": digest(final / "scratch.pt"),
                "log": digest(root / "train.jsonl"),
            }
        )
    )


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
