"""Secondary experiment after observing early collapse. Use identical Adam resets."""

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
from g62_train import account
from g63_ppo import prepare
from g64_collect import collect
from g64_schedule import get
from g65_policy import BASE, PRE, birth, path, source
from g65_ppo import training_rows
from g65_schedule import schedule, tasks
from v8_collect import digest

EXTRA = {"resume": 0.0, "explore": 0.01, "binary": 0.0}
STEPS = 48


def uniform_kl(log_prob, mask):
    n = mask.sum(1).float()
    return (-(log_prob.masked_fill(~mask, 0).sum(1) / n) - n.log()).mean()


def update(net, opt, data, arm, strength):
    phase = "win" if arm == "win" else "joint"
    episodes = training_rows(data, arm, False)
    batches, stats = pack(episodes, phase)
    stats["observed_drafts"] = sum(r["dtype"] == 10 for _, seq in data for r in seq)
    stats["used_drafts"] = sum(r["dtype"] == 10 for _, seq in episodes for r in seq)
    stats["reward"] = "W" if phase == "win" else ("(J+W)/2")
    menus = prepare(episodes, phase, stats)
    stats.update(maxerr=0.0, steps=0, kl=0.0)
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
            loss.backward()
            kl += float((-diff.detach() * old).sum()) * coef
        if menus:
            for b, e, m, old_log, coef in menus:
                new_log = F.log_softmax(net(b, e).masked_fill(~m, -1e7), 1)
                (-0.25 * (coef * (new_log - old_log).clamp(-0.2, 0.2)).sum()).backward()
                if strength and (b.dtype == 10).all() and not b.is_combat.any():
                    # Uniform over legal alternatives, averaged over eligible menus.
                    x = F.log_softmax(net(b, e).masked_fill(~m, -1e7), 1)
                    (strength * uniform_kl(x, m)).backward()
        if not math.isfinite(kl) or stats["maxerr"] > 5e-4:
            raise ValueError(("policy mismatch", stats))
        stats["kl"] = kl
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats


def run(key, n):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    strength = EXTRA[key]
    arm = "win" if key == "binary" else "full"
    plan = schedule(get())[PRE : PRE + STEPS]
    actor = birth(arm)
    prefix = path(arm, PRE)
    initial = torch.load(prefix / "scratch.pt", weights_only=True)
    if arm == "win" and any(
        not torch.equal(initial[k], v) for k, v in actor.state_dict().items()
    ):
        raise ValueError("expected zero steps in control")
    actor.load_state_dict(initial)
    opt = torch.optim.Adam(
        [p for p in actor.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    folder = BASE / key
    folder.mkdir(exist_ok=False)
    run_code = digest(Path(__file__))
    meta = {
        "key": key,
        "code": run_code,
        "plan": stamp(plan),
        "strength": strength,
        "init": identity(prefix),
        "source": digest(Path("GRAPH65_EXTRA.md")),
        "rules": source()["joyrm/settled30.py"],
    }
    with ThreadPoolExecutor(n) as pool, (folder / "train.jsonl").open("x") as f:
        for i in range(STEPS):
            start = actor.export(folder / "current")
            if i == 0 and start != meta["init"]:
                raise ValueError("wrong initialization")
            jobs = tasks(arm, folder / "current", [None] * PRE + plan, PRE + i)
            data = list(pool.map(collect, jobs))
            stats = update(actor, opt, data, arm, strength)
            stats.update(step=i + 1, source=start, cells=account(data))
            print(encode(stats), file=f, flush=True)
            if (i + 1) % 4 == 0 or i == 0:
                print(key, i + 1, stats["steps"], stats["maxerr"], flush=True)
    if run_code != digest(Path(__file__)):
        raise ValueError("changed training file")
    meta.update(
        weights=checkpoint(actor, path(key, PRE + STEPS)),
        history=digest(folder / "train.jsonl"),
    )
    (folder / "stamp.tmp").write_text(encode(meta))
    (folder / "stamp.tmp").replace(folder / "training.json")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
