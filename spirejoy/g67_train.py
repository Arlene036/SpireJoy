"""From scratch with paired reward timing and action-agnostic spread control."""

import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from g26_eval import encode, identity
from g26_train import checkpoint
from g27_train import pack
from g62_schedule import stamp
from g63_ppo import prepare
from g64_collect import collect
from g64_schedule import get
from g65_policy import PRE, STEPS, source
from g65_ppo import training_rows
from g65_schedule import schedule as original
from g65_schedule import tasks
from g66_train import batch_record, learner
from v8_collect import digest

BASE = Path("runs/g67")
KEYS = ("full", "win", "bare", "free", "joint")


def schedule(pools):
    plan = original(pools)
    for i in range(PRE // 2):
        a, b = i * 2 + 1, PRE + i
        plan[a], plan[b] = plan[b], plan[a]
    return plan


def limit(raw, mask, target):
    high = raw.masked_fill(~mask, -torch.inf).amax(1)
    low = raw.masked_fill(~mask, torch.inf).amin(1)
    return (high - low - target).relu().square()


def pressure(net, b, edge, y, mask):
    if b.is_combat.all():
        return "combat", limit(y - edge[..., 0], mask, 4.0)
    is_draft = b.dtype == 10
    if not is_draft.any():
        return None, None
    return "draft", limit((y - edge @ net.edges)[is_draft], mask[is_draft], 2.0)


def lock():
    return {
        **source(),
        **{
            p: digest(Path(p))
            for p in (
                "g66_train.py",
                "GRAPH66_PLAN.md",
                "GRAPH67_PLAN.md",
                "g67_train.py",
            )
        },
    }


def step(net, opt, data, arm, pre, regularize=True):
    phase = "win" if arm == "win" else "joint"
    episodes = training_rows(data, arm, pre)
    batches, stats = pack(episodes, phase)
    stats["observed_drafts"] = sum(r["dtype"] == 10 for _, seq in data for r in seq)
    stats["used_drafts"] = sum(r["dtype"] == 10 for _, seq in episodes for r in seq)
    stats["reward"] = "W" if phase == "win" else ("J/2" if pre else "(J+W)/2")
    # Construct first, filter later. This preserves the combat scale exactly.
    menus = prepare(episodes, phase, stats)
    kept = [x for x in menus if x[0].is_combat.all()]
    stats.update(maxerr=0.0, steps=0, kl=0.0, auxiliary=sum(len(x[2]) for x in kept))
    if not (stats["informative"] or stats["distinct"]):
        return stats
    for k in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for b, edge, z, m, logp, old, w, a, coef in batches:
            y = net(b, edge).masked_fill(~m, -1e7)
            if not k:
                stats["maxerr"] = max(
                    stats["maxerr"], float((y.detach() - z).abs().max())
                )
            diff = F.log_softmax(y, 1) - logp
            ratio = diff.exp()
            loss = (
                -coef * (w * torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)).sum()
            )
            key, excess = pressure(net, b, edge, y, m)
            if key:
                if not k:
                    stats[key + "_excess"] = stats.get(
                        key + "_excess", 0.0
                    ) + coef * float(excess.detach().sum())
                if regularize:
                    loss = loss + 0.01 * coef * excess.sum()
            loss.backward()
            kl += float((-diff.detach() * old).sum()) * coef
        for b, e, m, old_log, coef in kept:
            new_log = F.log_softmax(net(b, e).masked_fill(~m, -1e7), 1)
            (-0.25 * (coef * (new_log - old_log).clamp(-0.2, 0.2)).sum()).backward()
        if not math.isfinite(kl) or stats["maxerr"] > 5e-4:
            raise ValueError(("policy mismatch", stats))
        stats["kl"] = kl
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats


def train(name, arm, plan, net, opt, n, start, manifest, roll=collect):
    root = BASE / name
    root.mkdir(exist_ok=False, parents=True)
    folder = root / "current"
    weights = {str(start): checkpoint(net, root / f"step{start}")}
    src = lock()
    with ThreadPoolExecutor(n) as pool, (root / "train.jsonl").open("x") as log:
        for i in range(start, STEPS):
            key = net.export(folder)
            data = list(pool.map(roll, tasks(arm, folder, plan, i)))
            stats = step(
                net, opt, data, arm, i < PRE and name != "joint", name != "free"
            )
            record = batch_record(data, key, i, stats)
            print(encode(record), file=log, flush=True)
            if i + 1 in (16, PRE, STEPS):
                weights[str(i + 1)] = checkpoint(net, root / f"step{i + 1}")
                if i + 1 == PRE:
                    torch.save(opt.state_dict(), root / "adam.part")
                    (root / "adam.part").replace(root / "adam.pt")
            if i % 4 == 3 or i == start:
                print(
                    name,
                    i + 1,
                    len(record["signals"]),
                    stats["options"],
                    stats["steps"],
                    stats["maxerr"],
                    flush=True,
                )
    if src != lock():
        raise ValueError("training inputs changed")
    out = {
        "arm": arm,
        "name": name,
        "start": start,
        "source": src,
        "schedule": stamp(plan),
        "weights": weights,
        "tensors": {k: digest(root / f"step{k}/scratch.pt") for k in weights},
        "history": digest(root / "train.jsonl"),
        "extra": manifest,
    }
    if not start:
        out["adam"] = digest(root / "adam.pt")
    (root / "pending").write_text(encode(out))
    (root / "pending").replace(root / "training.json")
    info(name)


def info(name):
    root = BASE / name
    m = json.loads((root / "training.json").read_text())
    if (
        m["name"] != name
        or m["source"] != lock()
        or m["history"] != digest(root / "train.jsonl")
        or (not m["start"] and m["adam"] != digest(root / "adam.pt"))
    ):
        raise ValueError("changed inputs")
    for k, w in m["weights"].items():
        p = root / f"step{k}"
        if identity(p) != w or digest(p / "scratch.pt") != m["tensors"][k]:
            raise ValueError("changed weights")
    return m


if __name__ == "__main__":
    key = sys.argv[1]
    if key not in KEYS:
        raise ValueError(key)
    arm = "full" if key in ("joint", "free") else key
    train(key, arm, schedule(get()), *learner(arm), int(sys.argv[2]), 0, {})
