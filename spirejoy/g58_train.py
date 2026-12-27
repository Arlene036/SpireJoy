"""Joint PPO followed by private combat and build updates, with invariance checks."""

import sys
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from g26_eval import HEROES, encode
from g26_model import batch
from g26_train import checkpoint
from g27_train import update
from g56_play import info as prefix
from g56_policy import MID, SEED, STEPS
from g56_policy import path as prior
from g56_train import collect, policy
from g57_policy import START, shaped
from g57_train import distill
from g58_policy import ARMS, BASE, hashes, path
from joyrm.scratch27 import reward
from v8_collect import digest


def private_params(net, combat):
    modules = (
        (net.base.blocks[1], net.base.norm, net.base.head_combat)
        if combat
        else (net.build, net.norm, net.base.head_ooc)
    )
    return [p for layer in modules for p in layer.parameters()]


@contextmanager
def isolate(net, combat):
    net.zero_grad(set_to_none=True)
    group = set(private_params(net, combat))
    previous = {p: p.requires_grad for p in net.parameters()}
    protected = {p: p.detach().clone() for p in net.parameters() if p not in group}
    try:
        for p in protected:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in previous.items():
            p.requires_grad_(flag)
        net.zero_grad(set_to_none=True)
        if any(not torch.equal(p, v) for p, v in protected.items()):
            raise ValueError("auxiliary gradients escaped the private path")


def target(rows, mask, mode):
    if mode not in ("return", "uniform"):
        raise ValueError(mode)
    returns = torch.zeros_like(mask, dtype=torch.float32)
    for i, r in enumerate(rows):
        qs = [reward(x, "joint") for x in r["branches"]]
        if len(qs) != r["n_classes"] or len(qs) != int(mask[i].sum()):
            raise ValueError("incomplete sweep")
        returns[i, : len(qs)] = torch.tensor(qs)
    scores = returns / 0.05 if mode == "return" else torch.zeros_like(returns)
    return torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=1)


def draft(net, opt, data, i, mode, bank):
    bank.extend(r for _, xs in data for r in xs if r["dtype"] == 10 and "branches" in r)
    if not bank:
        return {"steps": 0, "kl": 0.0, "bank": 0}
    gen = torch.Generator().manual_seed(580000 + i)
    scores = []
    for _ in range(4):
        rows = [bank[j] for j in torch.randperm(len(bank), generator=gen)[:32].tolist()]
        b, e, _, m = batch(rows)
        p = target(rows, m, mode)
        z = net(b, torch.zeros_like(e)).masked_fill(~m, -1e7)
        loss = F.kl_div(F.log_softmax(z, 1), p, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            private_params(net, False), 0.5, error_if_nonfinite=True
        )
        opt.step()
        scores.append(float(loss.detach()))
    return {"steps": len(scores), "kl": sum(scores) / len(scores), "bank": len(bank)}


def run(arm, n, smoke=False):
    combat, mode = ARMS[arm]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = hashes()
    parent = prefix("wide")
    root = BASE / ("smoke" if smoke else arm)
    root.mkdir(parents=True, exist_ok=smoke)
    actor = policy()
    actor.load_state_dict(
        torch.load(prior("wide", MID) / "scratch.pt", weights_only=True)
    )
    weights = {str(MID): checkpoint(actor, root / f"step{MID}")}
    if weights[str(MID)] != parent["weights"][str(MID)]:
        raise ValueError("wrong initialization")
    params = [x for x in actor.parameters() if x.requires_grad]
    opt = torch.optim.Adam(params, lr=0.00065, eps=1e-6)
    aux = torch.optim.Adam(private_params(actor, True), lr=0.0015, eps=1e-6)
    fit = torch.optim.Adam(private_params(actor, False), lr=0.00065, eps=1e-6)
    bank = deque(maxlen=128)
    with ThreadPoolExecutor(n) as pool, (root / "train.jsonl").open("w") as log:
        for i in range(MID, MID + 2 if smoke else STEPS):
            folder = root / "current"
            start = (156300000 if smoke else START) - 8 * MID
            initial = actor.export(folder)
            tasks = [
                (
                    folder,
                    h,
                    start + 8 * i + j,
                    stream,
                    "guard",
                    {0: "10", 2: "1,2"}.get(j % 4) if stream == 1 else None,
                )
                for j in range(8)
                for h in HEROES
                for stream in (1, 2)
            ]
            data = list(pool.map(collect, tasks))
            used = shaped(data, (i - MID) / (MID - 1))
            stage = "joint"
            stats = update(actor, opt, used, stage)
            if combat:
                with isolate(actor, True):
                    stats["aux"] = distill(actor, aux, data, i)
            if mode:
                with isolate(actor, False):
                    stats["draft_fit"] = draft(actor, fit, used, i, mode, bank)
            extra = Counter()
            for r, rows in data:
                for row in rows:
                    if "branches" in row:
                        label = "combat" if row["is_combat"] else "draft"
                        extra[label] += 1
                        extra[label + "_actions"] += len(row["branches"])
                        extra["branch_wins"] += sum(x["won"] for x in row["branches"])
            cells = {
                h: {
                    k: sum(x[k] for x, _ in data if x["hero"] == h)
                    for k in ("floor", "won", "acts", "joy", "cap", "branch_cap")
                }
                for h in HEROES
            }
            record = dict(
                step=i + 1,
                source=initial,
                phase=stage,
                cells=cells,
                counts=extra,
                **stats,
            )
            print(encode(record), file=log, flush=True)
            if i + 1 in (MID, MID + 32, STEPS) and not smoke:
                weights[str(i + 1)] = checkpoint(actor, path(arm, i + 1))
            if i % 8 == 7 or i == 0 or smoke:
                print(
                    arm,
                    i + 1,
                    stage,
                    [round(v["floor"] / 16, 2) for v in cells.values()],
                    stats["maxerr"],
                    stats["steps"],
                    flush=True,
                )
    if hashes() != source:
        raise ValueError("training source changed")
    out = {
        "arm": arm,
        "seed": SEED,
        "plan": "guard",
        "source": source,
        "prefix": parent["tensors"][str(MID)],
        "weights": weights,
        "tensors": {k: digest(root / ("step" + k) / "scratch.pt") for k in weights},
        "history": digest(root / "train.jsonl"),
        "steps": STEPS - MID,
    }
    (root / "training.json").write_text(encode(out))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), "smoke" in sys.argv[3:])
