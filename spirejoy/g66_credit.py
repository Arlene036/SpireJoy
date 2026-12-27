"""Replay the primary pretraining. Attribute movement using the realized Adam denominator.

At each step, split the clipped gradient and first moment across draft, other build
and combat, keeping each menu term separate. The second moment stays that of the actual joint run. Compute the
first-order change to fixed-panel skip log odds. The residual includes curvature
and rounding. No panel datum or diagnostic gradient enters the optimizer.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from g26_eval import encode
from g27_train import pack
from g63_ppo import prepare
from g64_collect import collect
from g64_schedule import get
from g65_credit import Attribution
from g65_policy import PRE, birth
from g65_ppo import training_rows
from g65_schedule import schedule, tasks
from g66_play import BASE
from v8_collect import digest


def replay(actor, opt, data, attr):
    episodes = training_rows(data, "full", True)
    attr.targets(episodes)
    batches, stats = pack(episodes, "joint")
    menus = prepare(episodes, "joint", stats)
    if not (stats["informative"] or stats["distinct"]):
        return
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        attr.reset()
        kl = 0.0
        last = None
        for b, e, _, m, logp, old, w, a, coef in batches:
            family = 2 if b.is_combat.all() else 0 if (b.dtype == 10).all() else 1
            if last is not None and family != last:
                attr.mark(last)
            last = family
            diff = F.log_softmax(actor(b, e).masked_fill(~m, -1e7), 1) - logp
            ratio = diff.exp()
            (
                -coef * (w * torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)).sum()
            ).backward()
            kl += float((-diff.detach() * old).sum()) * coef
        attr.mark(last)
        for b, e, m, prev, coef in menus:
            if not b.is_combat.all():
                continue
            new = F.log_softmax(actor(b, e).masked_fill(~m, -1e7), 1)
            (-0.25 * (coef * (new - prev).clamp(-0.2, 0.2)).sum()).backward()
            attr.mark(4)
        if kl > 0.012:
            break
        attr.step(opt)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor = birth("full")
    attr = Attribution(actor)
    opt = torch.optim.Adam(attr.params, lr=0.00065, eps=1e-6)
    plan = schedule(get())
    out = {
        "code": digest(Path(__file__)),
        "panel": digest(Path("runs/g62/hold/complete.json")),
        "exports": [],
        "attribution": digest(Path("g65_credit.py")),
    }
    with (
        TemporaryDirectory() as tmp,
        ThreadPoolExecutor(3) as pool,
        (BASE / "full/train.jsonl").open() as f,
    ):
        for i in range(PRE):
            key = actor.export(Path(tmp))
            r = json.loads(next(f))
            if r["source"] != key or r["reward"] != "J/2":
                raise ValueError(("drift", i))
            out["exports"].append(key["build"])
            data = list(pool.map(collect, tasks("full", Path(tmp), plan, i)))
            replay(actor, opt, data, attr)
            if (i + 1) % 8 == 0:
                out[str(i + 1)] = attr.report()
                print(i + 1, out[str(i + 1)], flush=True)
            if i + 1 in (16, PRE):
                p = BASE / "full" / f"step{i + 1}" / "scratch.pt"
                state = torch.load(p, weights_only=True)
                if any(
                    not torch.equal(state[k], v) for k, v in actor.state_dict().items()
                ):
                    raise ValueError("wrong tensors")
                out[str(i + 1)]["verified"] = digest(p)
    target = Path("results/graph66-credit.json")
    tmp = target.with_suffix(".partial")
    tmp.write_text(encode(out) + "\n")
    tmp.replace(target)


if __name__ == "__main__":
    main()
