"""Continue stage two from the self-trained Practice actor with fixed navigation."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

import g89_collect
from g26_eval import encode, identity
from g26_train import checkpoint
from g71_credit import evidence
from g76_play import configured
from g76_train import read_net
from g83_policy import audit
from g87_schedule import FROZEN, curriculum
from g88_bank import INDEX, load
from g89_collect import rollout, tasks
from g89_policy import joint
from g92_mix import BIN, configure
from g92_policy import Practice
from g97_play import BASE, NEW, PARENT, TEST, navdir, route
from v8_collect import digest

EXTRA = 24
START = 237900000


def sources(k):
    names = [
        "g97_joint.py",
        "g97_play.py",
        "g97_eval.py",
        "GRAPH97_PLAN.md",
        "g89_collect.py",
        "g89_policy.py",
        "g73_policy.py",
        "g92_policy.py",
        "g92_mix.py",
        "joyrm/settled30.py",
        FROZEN,
        INDEX,
        BIN,
        PARENT / "complete.json",
        PARENT / "step128/scratch.pt",
        navdir(k) / "build.e2ew",
    ]
    if k == "full":
        names.append(navdir(k) / "training.json")
    return {str(p): digest(Path(p)) for p in names}


def keep(data):
    # Exclude both fixed decision types from the trainable policy ratio.
    return [(m, [r for r in seq if r["dtype"] not in (9, 15)]) for m, seq in data]


def schedule():
    plan = curriculum()
    for i, b in enumerate(plan[104:]):
        for j, item in enumerate(b):
            if not item[3]:
                item[1] = START + 16 * i + j
    if len(plan[104:]) != EXTRA or set(TEST).intersection(
        x[1] for b in plan for x in b
    ):
        raise ValueError("schedule overlap")
    return plan


def jobs(folder, plan, i):
    return [
        (*row[:3], 97100000 + 32 * i + j, *row[4:])
        for j, row in enumerate(tasks("full", folder, plan, i))
    ]


def run(k, n):
    if k not in NEW:
        raise ValueError(k)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = BASE / k
    lock = sources(k)
    records = load()
    plan = schedule()
    parent = PARENT / "step128"
    if (
        identity(parent)
        != json.loads((PARENT / "complete.json").read_text())["weights"]["128"]
    ):
        raise ValueError("changed Practice actor")
    net = read_net(parent).train()
    anchor = deepcopy(net).eval().requires_grad_(False)
    tutor = Practice(net)
    opt = torch.optim.Adam(
        (p for p in net.parameters() if p.requires_grad), lr=0.00035, eps=1e-6
    )

    def sampler(*a, **kw):
        c, e = configured(*a, **kw)
        configure(c, e, "long")
        route(e, k)
        return c, e

    root.mkdir(exist_ok=False)
    current = root / "current"
    if net.export(current) != identity(parent):
        raise ValueError("wrong parent tensors")
    memory = {}
    with (
        patch.object(g89_collect, "configured", sampler),
        patch.object(
            torch, "load", side_effect=AssertionError("unexpected checkpoint")
        ),
        ThreadPoolExecutor(n) as pool,
        (root / "train.jsonl").open("x") as out,
    ):
        for i in range(104, 128):
            src = net.export(current)
            samples = list(pool.map(rollout, jobs(current, plan, i)))
            all_forks = audit(samples)
            result = joint(net, opt, keep(samples), anchor, memory, i, "full", records)
            result["all_forks"] = all_forks
            if result["sweeps"] + sum(
                "branches" in r and r["dtype"] in (9, 15)
                for _, rs in samples
                for r in rs
            ) != sum(c["menus"] for c in all_forks.values()):
                raise ValueError("missing fork after routing")
            result.update(
                transfer=tutor.learn(samples, i),
                step=i + 25,
                source=src,
                outcomes=evidence(samples),
                fixed=sum(r["dtype"] in (9, 15) for _, rs in samples for r in rs),
                paired=[
                    [
                        m["hero"],
                        m["opening"],
                        m["stream"],
                        m["kind"],
                        m["restart"],
                        m["won"],
                        m["raw"],
                    ]
                    for m, _ in samples
                ],
            )
            if (
                result["maxerr"] > 5e-4
                or not result["steps"]
                or result["reward"] != "(J+W)/2"
            ):
                raise ValueError("joint update failed")
            print(encode(result), file=out, flush=True)
            print(k, i + 25, result["maxerr"], result["fixed"], flush=True)
    final = root / "step152"
    hashes = checkpoint(net, final)
    if lock != sources(k) or any(
        hashes[x] == identity(parent)[x] for x in ("combat", "build")
    ):
        raise ValueError("input drift or no joint update")
    meta = {
        "actor": k,
        "files": lock,
        "weights": hashes,
        "log": digest(root / "train.jsonl"),
        "tensor": digest(final / "scratch.pt"),
    }
    (root / "complete.json").write_text(encode(meta))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
