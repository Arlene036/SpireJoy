"""Replay the primary pretraining. Attribute movement using the realized Adam denominator.

At each step, split the clipped gradient and first moment across draft, other build
and combat, keeping each menu term separate. The second moment stays that of the actual joint run. Compute the
first-order change to fixed-panel skip log odds. The residual includes curvature
and rounding. No panel datum or diagnostic gradient enters the optimizer.
"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from g26_eval import HEROES, encode
from g26_model import batch
from g27_train import pack
from g62_panel import rows
from g63_ppo import prepare
from g64_collect import collect
from g64_schedule import get
from g65_policy import BASE, PRE, birth, path
from g65_ppo import training_rows
from g65_schedule import schedule, tasks
from v8_collect import digest

NAMES = ("draft", "other", "combat", "draft_menu", "combat_menu")


class Attribution:
    def __init__(self, actor):
        self.actor = actor
        self.params = [p for p in actor.parameters() if p.requires_grad]
        self.moments = {p: [torch.zeros_like(p) for _ in NAMES] for p in self.params}
        self.panel = {h: [] for h in HEROES}
        for r in rows("hold"):
            if r["kind"] == "draft" and np.count_nonzero(r["cls_kind"] == 18) == 1:
                self.panel[r["hero"]].append(r)
        self.parts = {h: Counter() for h in HEROES}
        with torch.no_grad():
            self.start = self.log_odds()
        self.peak = 0.0
        self.steps = 0
        self.credit = {h: Counter() for h in HEROES}

    def log_odds(self):
        out = {}
        for h, rs in self.panel.items():
            value = 0.0
            for i in range(0, len(rs), 48):
                b, e, _, m = batch(rs[i : i + 48])
                skip = (b.cls_kind == 18) & m
                z = self.actor(b, e)
                value = value + (
                    z[skip] - z.masked_fill(skip | ~m, -1e7).logsumexp(1)
                ).sum() / len(rs)
            out[h] = value
        return out

    def targets(self, episodes):
        for g, rs in episodes:
            a = self.credit[g["hero"]]
            for r in rs:
                if r["dtype"] != 10 or np.count_nonzero(r["cls_kind"] == 18) != 1:
                    continue
                take = r["cls_kind"] == 17
                if not take.any() or take.sum() + 1 != r["n_classes"]:
                    a["nonstandard"] += 1
                    continue
                scores = r["branches"]
                a["menus"] += 1
                for f in ("joy", "cleared", "burst", "chain", "flow", "reuse"):
                    q = np.array([x[f] if f in x else x["axes"][f] for x in scores])
                    d = float(q[~take].item() - q[take].mean())
                    a[f] += d
                    if f == "joy":
                        a.update(ahead=int(d > 1e-8), behind=int(d < -1e-8))

    def reset(self):
        self.grad = {p: [torch.zeros_like(p) for _ in NAMES] for p in self.params}
        self.last = {}

    def mark(self, k):
        for p in self.params:
            if p.grad is not None:
                x = p.grad.detach().clone()
                self.grad[p][k] += x - self.last.get(p, 0.0)
                self.last[p] = x

    def step(self, opt):
        grad = {
            h: torch.autograd.grad(v, self.params, allow_unused=True)
            for h, v in self.log_odds().items()
        }
        norm = torch.nn.utils.clip_grad_norm_(self.params, 0.5, error_if_nonfinite=True)
        scale = (0.5 / (norm + 1e-6)).clamp(max=1.0)
        old = [p.detach().clone() for p in self.params]
        opt.step()
        self.steps += 1
        a, b = opt.param_groups[0]["betas"]
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            state = opt.state[p]
            t = int(state["step"])
            denom = (state["exp_avg_sq"] / (1 - b**t)).sqrt() + 1e-6
            change = torch.zeros_like(p)
            for j, k in enumerate(NAMES):
                x = self.moments[p][j]
                x.mul_(a).add_(self.grad[p][j] * scale, alpha=1 - a)
                dx = -(0.00065 / (1 - a**t)) * x / denom
                change += dx
                for h in HEROES:
                    d = grad[h][i]
                    if d is not None:
                        self.parts[h][k] += float((dx * d).sum())
            err = float((p.detach() - old[i] - change).abs().max())
            self.peak = max(self.peak, err)
            if err > 5e-6:
                raise ValueError("decomposition error")

    @torch.no_grad()
    def report(self):
        end = self.log_odds()
        result = {"steps": self.steps, "max_param_error": self.peak}
        for h in HEROES:
            d = float(end[h] - self.start[h].detach())
            result[h] = {
                "n": len(self.panel[h]),
                "start": float(self.start[h].detach()),
                "end": float(end[h]),
                "actual": d,
                "linear": dict(self.parts[h]),
                "residual": d - sum(self.parts[h].values()),
                "q": dict(self.credit[h]),
            }
        return result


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
            new = F.log_softmax(actor(b, e).masked_fill(~m, -1e7), 1)
            (-0.25 * (coef * (new - prev).clamp(-0.2, 0.2)).sum()).backward()
            attr.mark(4 if b.is_combat.all() else 3)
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
                p = path("full", i + 1) / "scratch.pt"
                state = torch.load(p, weights_only=True)
                if any(
                    not torch.equal(state[k], v) for k, v in actor.state_dict().items()
                ):
                    raise ValueError("wrong tensors")
                out[str(i + 1)]["verified"] = digest(p)
    target = Path("results/graph65-credit.json")
    tmp = target.with_suffix(".partial")
    tmp.write_text(encode(out) + "\n")
    tmp.replace(target)


if __name__ == "__main__":
    main()
