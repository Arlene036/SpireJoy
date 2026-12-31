"""Joint training from our 152-batch actor on uniform or outcome-sensitive decision points."""

import json
import sys
from collections import Counter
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
from g88_bank import load
from g89_collect import rollout, tasks
from g89_policy import joint
from g97_joint import keep
from g98_train import verify_counts
from g102_play import configure
from g102_schedule import schedule as previous
from g106_train import Replay, archive, original_route
from g106_train import sources as inherited
from g109_play import home
from g110_bank import BASE, TEST
from v8_collect import digest

PARENT = home("control") / "step152"
NEW = ("control", "local", "full")


def sources(k):
    names = [
        "GRAPH110_PLAN.md",
        "g110_train.py",
        "g110_bank.py",
        PARENT / "scratch.pt",
        PARENT.parent / "complete.json",
    ]
    if k != "control":
        from g110_plan import proof

        names.extend(proof())
    return inherited("full") | {str(p): digest(Path(p)) for p in names}


def schedule(k):
    plan = previous("full")
    for i, group in enumerate(plan[104:]):
        for j, x in enumerate(group):
            if not x[3]:
                x[1] = 267500000 + i * 16 + j
    if k != "control":
        from g110_plan import inject

        inject(plan, k)
    if set(TEST).intersection(x[1] for group in plan for x in group) or any(
        len({(x[0], x[1], len(x[3])) for x in group}) != 16 for group in plan[104:]
    ):
        raise ValueError("overlap")
    return plan


class Tutor(Replay):
    def learn(self, data, i):
        t = super().learn(data, i)
        counts = Counter()
        roots = {}
        for meta, seq in data:
            for r in seq:
                counts.update(verify_counts(r, True))
            if (
                not meta["kind"].startswith("lead")
                or not seq
                or "branches" not in seq[0]
            ):
                continue
            r = seq[0]
            out = [v["streams"][0] for v in r["branches"]]
            if len(out) != r["n_classes"] or len(out) < 2 or not r["is_combat"]:
                raise ValueError("incomplete root")
            roots[meta["hero"] + "/" + meta["kind"]] = {
                "assisted": not meta["raw"],
                "outcomes": [
                    [a["won"], a["joy"], a["next_clear"], a["local"]] for a in out
                ],
            }
        if len(roots) != 4 or counts["mismatch"]:
            raise ValueError("missing roots or mismatched copies")
        return dict(t, copies=counts, combat_roots=roots)


def jobs(folder, plan, i):
    return [
        (*row[:3], 110970000 + 32 * i + j, *row[4:])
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
    plan = schedule(k)
    parent = PARENT
    if (
        identity(parent)
        != json.loads((PARENT.parent / "complete.json").read_text())["weights"]
    ):
        raise ValueError("changed Practice actor")
    net = read_net(parent).train()
    anchor = deepcopy(net).eval().requires_grad_(False)
    tutor = Tutor(net)
    tutor.pool = archive()
    opt = torch.optim.Adam(
        (p for p in net.parameters() if p.requires_grad), lr=0.00035, eps=1e-6
    )

    def sampler(*a, **kw):
        c, e = configured(*a, **kw)
        configure(c, e, "long")
        original_route(e, "full")
        return c, e

    root.mkdir(exist_ok=False, parents=True)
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
                step=i + 49,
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
            print(k, i + 49, result["maxerr"], result["fixed"], flush=True)
    final = root / "step176"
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
