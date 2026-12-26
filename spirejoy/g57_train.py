"""From the Joy-only PPO prefix. No demonstrations or trained experts."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.nn import functional as F

from g26_eval import HEROES, encode
from g26_model import batch
from g26_train import checkpoint
from g27_train import update
from g56_play import info as prefix
from g56_policy import MID, SEED, STEPS
from g56_policy import START as FIRST
from g56_policy import path as prior
from g56_train import collect, policy
from g57_policy import ARMS, BASE, START, hashes, path, shaped
from v8_collect import digest


def distill(net, opt, data, i):
    rows = [a for _, xs in data for a in xs if a["is_combat"]]
    gen = torch.Generator().manual_seed(SEED + i)
    picks = torch.randperm(len(rows), generator=gen)[:1024].tolist()
    rows = sorted([rows[j] for j in picks], key=lambda a: a["n_tok"])
    total = 0.0
    good = 0
    for j in torch.randperm((len(rows) + 63) // 64, generator=gen).tolist():
        part = rows[64 * j : 64 * j + 64]
        b, edge, _, m = batch(part)
        q = (edge[..., 0] * 1.5).masked_fill(~m, -1e7)
        z = net(b, torch.zeros_like(edge)).masked_fill(~m, -1e7)
        loss = F.kl_div(F.log_softmax(z, 1), q.softmax(1), reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        total += float(loss.detach()) * len(part)
        good += int((q.gather(1, z.detach().argmax(1, keepdim=True)) == 0).sum())
    return {"menus": len(rows), "divergence": total / max(len(rows), 1), "top": good}


def run(arm, n, smoke=False):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = hashes()
    parent = prefix("wide")
    root = BASE / ("smoke" if smoke else arm)
    root.mkdir(parents=True, exist_ok=smoke)
    actor = policy()
    weights = {}
    first = 0 if arm == "victory" else MID
    if first:
        actor.load_state_dict(
            torch.load(prior("wide", MID) / "scratch.pt", weights_only=True)
        )
    weights[str(first)] = checkpoint(actor, root / f"step{first}")
    if weights[str(first)] != parent["weights"][str(first)]:
        raise ValueError("wrong initial state")
    params = [x for x in actor.parameters() if x.requires_grad]
    aux = torch.optim.Adam(params, lr=0.0015, eps=1e-6)
    with ThreadPoolExecutor(n) as pool, (root / "train.jsonl").open("w") as log:
        for i in range(first, first + 2 if smoke else STEPS):
            if i in (first, MID):
                opt = torch.optim.Adam(params, lr=0.00065, eps=1e-6)
            folder = root / "current"
            start = (FIRST if i < MID else START - 8 * MID) if not smoke else 154300000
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
            used = (
                shaped(data, (i - MID) / (MID - 1))
                if arm in ("course", "full")
                else data
            )
            stage = "win" if arm == "victory" else "joint"
            stats = update(actor, opt, used, stage)
            if arm in ("distill", "full"):
                stats["aux"] = distill(actor, aux, data, i)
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
        "prefix": None if not first else parent["tensors"][str(first)],
        "weights": weights,
        "tensors": {k: digest(root / ("step" + k) / "scratch.pt") for k in weights},
        "history": digest(root / "train.jsonl"),
        "steps": STEPS - first,
    }
    (root / "training.json").write_text(encode(out))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), "smoke" in sys.argv[3:])
