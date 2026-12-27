"""Where did victory enter PPO? Reconstruct the first gradient at saved checkpoints."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from g26_eval import encode, identity
from g27_train import pack
from g31_fresh import suppress_victory
from g60_rows import policy
from g62_collect import collect
from g62_policy import BASE, path
from g62_schedule import get, schedule, stamp, tasks
from g62_train import account
from v8_collect import digest


def group(name):
    if name.startswith(("build.", "norm.", "base.head_ooc.")):
        return "build"
    if name.startswith(("base.blocks.1.", "base.norm.", "base.head_combat.")):
        return "combat"
    return "shared"


def gradient(net, episodes, phase):
    net.zero_grad(set_to_none=True)
    batches, stats = pack(episodes, phase)
    active = {"combat": 0, "draft": 0, "other": 0}
    for b, edge, z, m, logp, _, w, a, coef in batches:
        y = net(b, edge).masked_fill(~m, -1e7)
        if (y.detach() - z).abs().max().item() > 5e-4:
            raise ValueError("collection drift")
        masks = (w * a != 0).any(dim=1)
        active["combat"] += int((masks & b.is_combat).sum())
        active["draft"] += int((masks & ~b.is_combat & (b.dtype == 10)).sum())
        active["other"] += int((masks & ~b.is_combat & (b.dtype != 10)).sum())
        ratio = (F.log_softmax(y, 1) - logp).exp()
        weight = coef * (0.5 if phase == "win" else 1)
        loss = -weight * (w * torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)).sum()
        loss.backward()
    vectors = {k: [] for k in ("build", "combat", "shared")}
    for name, p in net.named_parameters():
        if p.requires_grad:
            vectors[group(name)].append(
                (torch.zeros_like(p) if p.grad is None else p.grad)
                .detach()
                .flatten()
                .double()
            )
    return {k: torch.cat(v) for k, v in vectors.items()}, active, stats


def summarize(a, b, c):
    norms = [z.norm().item() for z in (a, b, c)]
    err = (a + b - c).norm().item()
    if err > 1.0e-5:
        raise ValueError("loss decomposition failed")
    return {
        "J": norms[0],
        "W": norms[1],
        "combined": norms[2],
        "error": err,
        "cos": float(a @ b) / (norms[0] * norms[1]) if norms[0] * norms[1] else None,
    }


def replay(pool, plan, i):
    f = path("full", i)
    net = policy()
    net.load_state_dict(torch.load(f / "scratch.pt", weights_only=True))
    actual = json.loads((BASE / "full/train.jsonl").read_text().splitlines()[i])
    data = list(pool.map(collect, tasks("full", f, plan, i)))
    if actual["source"] != identity(f) or actual["cells"] != account(data):
        raise ValueError("PPO replay mismatch")
    a, ja, _ = gradient(net, suppress_victory(data), "joint")
    b, wa, _ = gradient(net, data, "win")
    c, ca, stats = gradient(net, data, "joint")
    if any(actual[k] != v for k, v in stats.items()):
        raise ValueError("update mismatch")
    return {
        "checkpoint": digest(f / "scratch.pt"),
        "batch": i + 1,
        "active": {"J": ja, "W": wa, "combined": ca},
        "norms": {k: summarize(a[k], b[k], c[k]) for k in a},
    }


def main(n):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = schedule(get())
    out = {"source": digest(Path(__file__)), "schedule": stamp(plan), "batches": []}
    with ThreadPoolExecutor(n) as pool:
        for i in (0, 16):
            r = replay(pool, plan, i)
            out["batches"].append(r)
            print(i, r["active"], r["norms"], flush=True)
    Path("results/graph62-gradient.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
