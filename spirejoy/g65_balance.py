"""Post-hoc sensitivity at the frozen pretraining boundary. Never update weights.

Use the same signed and PPO losses as training, before the first optimizer step.
The separate KL term has support only on the swept draft batch. Norms below are
on raw gradients, not parameter deltas after Adam. Only batch 65 is on the
actual path. The rest are fixed-policy resamples of scheduled training starts.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from g26_eval import encode
from g27_train import pack
from g62_schedule import stamp
from g63_ppo import prepare
from g64_collect import collect
from g64_schedule import get
from g65_policy import BASE, PRE, birth, path
from g65_ppo import training_rows
from g65_regular import uniform_kl
from g65_schedule import schedule, tasks
from v8_collect import digest

LIMIT = 16


def parameters(net):
    for name, p in net.named_parameters():
        if p.requires_grad:
            if name.startswith(("norm.", "build.", "base.head_ooc.")):
                arm = "build"
            elif name.startswith(("base.norm.", "base.blocks.1.", "base.head_combat.")):
                arm = "combat"
            else:
                arm = "shared"
            yield arm, p


def measure(net, data, term):
    net.zero_grad(set_to_none=True)
    episodes = training_rows(data, "full", term == "joy")
    phase = "win" if term == "win" else "joint"
    pp, stats = pack(episodes, phase)
    menus = prepare(episodes, phase, stats)
    active = bool(stats["informative"] or stats["distinct"])
    if term != "uniform" and active:
        for b, e, z, m, old, _, w, a, coef in pp:
            logits = net(b, e).masked_fill(~m, -1e7)
            if (logits.detach() - z).abs().max() > 5e-4:
                raise ValueError("sampling mismatch")
            r = (F.log_softmax(logits, 1) - old).exp()
            (-coef * (w * torch.minimum(r * a, r.clamp(0.8, 1.2) * a)).sum()).backward()
    if active:
        for b, e, m, old, coef in menus:
            if term == "uniform" and (b.is_combat.any() or not (b.dtype == 10).all()):
                continue
            p = F.log_softmax(net(b, e).masked_fill(~m, -1e7), 1)
            if term == "uniform":
                (0.01 * uniform_kl(p, m)).backward()
            else:
                (-0.25 * (coef * (p - old).clamp(-0.2, 0.2)).sum()).backward()
    pieces = {k: [] for k in ("build", "combat", "shared")}
    for k, param in parameters(net):
        g = param.grad if param.grad is not None else torch.zeros_like(param)
        pieces[k].append(g.flatten())
    return {k: torch.cat(v) * (0.5 if term == "win" else 1) for k, v in pieces.items()}


def vector(j, w, u, t):
    diff = float((j + w - t).abs().max())
    if diff > 2e-6:
        raise ValueError("nonadditive rewards")

    def cosine(a, b):
        d = a.norm() * b.norm()
        return float(a @ b / d) if d else None

    return {
        "err": diff,
        "joy": float(j.norm()),
        "win": float(w.norm()),
        "uniform": float(u.norm()),
        "joint": float(t.norm()),
        "after": float((t + u).norm()),
        "cos_joy_win": cosine(j, w),
        "cos_joint_uniform": cosine(t, u),
        "cos_joint_after": cosine(t, t + u),
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = birth("full")
    folder = path("base")
    checkpoint = folder / "scratch.pt"
    net.load_state_dict(torch.load(checkpoint, weights_only=True))
    plan = schedule(get())
    logs = (BASE / "full/train.jsonl").read_text().splitlines()
    out = {
        "actor": digest(checkpoint),
        "plan": stamp(plan[PRE : PRE + LIMIT]),
        "code": digest(Path(__file__)),
        "batches": [],
    }
    with ThreadPoolExecutor(2) as pool:
        for i in range(PRE, PRE + LIMIT):
            data = list(pool.map(collect, tasks("full", folder, plan, i)))
            if i == PRE:
                _, stats = pack(training_rows(data, "full", False), "joint")
                old = json.loads(logs[i])
                if any(stats[k] != old[k] for k in stats):
                    raise ValueError("batch mismatch")
            grads = [measure(net, data, t) for t in ("joy", "win", "uniform", "joint")]
            r = {k: vector(*(x[k] for x in grads)) for k in grads[0]}
            r["all"] = vector(*(torch.cat(list(x.values())) for x in grads))
            out["batches"].append(r)
            print(i + 1, r["all"], flush=True)
    if digest(checkpoint) != out["actor"]:
        raise ValueError("snapshot changed")
    Path("results/graph65-balance.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
