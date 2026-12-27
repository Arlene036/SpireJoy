"""Replay a few real pretraining updates and measure local pressure on skip.

Differentiate raw losses at the behavior parameters. No optimizer, clipping of
gradient norms or parameter update. This is not an attribution of Adam steps.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from g26_eval import HEROES, encode
from g26_model import batch
from g27_train import pack
from g63_ppo import prepare
from g65_ppo import training_rows
from g65_schedule import tasks
from g71_credit import evidence
from g75_collect import collect
from g75_gate import panel
from g75_play import BASE
from g75_policy import spread
from g75_train import curriculum, files, read_net
from v8_collect import digest


def vector(net, objective):
    params = [x for x in net.parameters() if x.requires_grad]
    terms = torch.autograd.grad(objective, params, allow_unused=True)
    return torch.cat(
        [
            (x if x is not None else torch.zeros_like(p)).flatten()
            for x, p in zip(terms, params, strict=True)
        ]
    ).double()


def local(net, data, states, reg):
    episodes = training_rows(data, "full", True)
    batches, stats = pack(episodes, "joint")
    terms = {}

    def append(key, loss):
        terms[key] = terms.get(key, 0) + vector(net, loss)

    for b, e, z, m, logp, _, w, a, coef in batches:
        y = net(b, e).masked_fill(~m, -1e7)
        if float((y.detach() - z).abs().max()) > 5e-4:
            raise ValueError("replay logits changed")
        ratio = (F.log_softmax(y, 1) - logp).exp()
        if b.is_combat.all():
            tag = "combat"
        elif (b.dtype == 10).all():
            tag = "draft"
            if reg:
                raw = net(b, torch.zeros_like(e))
                append("spread", 0.03 * coef * spread(raw, m).sum())
        else:
            if (b.dtype == 10).any():
                raise ValueError("mixed group")
            tag = "other"
        append(
            tag, -coef * (w * torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)).sum()
        )
    for b, e, m, logp, coef in prepare(episodes, "joint", stats):
        if b.is_combat.all():
            diff = F.log_softmax(net(b, e).masked_fill(~m, -1e7), 1) - logp
            append("combat", -0.25 * (coef * diff.clamp(-0.2, 0.2)).sum())
    b, e, _, m = batch(states)
    p = net(b, e).masked_fill(~m, -1e7).softmax(1)
    skip = p.masked_select(m & (b.cls_kind == 18))
    if skip.numel() != len(states):
        raise ValueError("incorrect probe")
    direction = vector(net, skip.mean())
    terms["total"] = sum(terms.values())
    return {
        "skip": float(skip.detach().mean()),
        "influence": {k: float(-v @ direction) for k, v in terms.items()},
        "norm": {k: float(v.norm()) for k, v in terms.items()},
    }


def main(n):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    states = [x for h in HEROES for _, x in panel(h, True)]
    doc = {
        "menus": len(states),
        "source": digest(Path(__file__)),
        "probe": digest(Path("results/graph74-panel.json")),
        "checkpoints": {},
    }
    with ThreadPoolExecutor(n) as pool:
        for arm in ("full", "free"):
            plan = curriculum(arm)
            rows = list(
                map(
                    json.loads,
                    (BASE / arm / "train.jsonl").read_text().splitlines()[:64],
                )
            )
            for i in (0, 16, 32, 48):
                f = BASE / arm / f"step{i}"
                if files(f) != rows[i]["source"]:
                    raise ValueError("different checkpoint")
                net = read_net(f)
                net.warm = True
                data = list(pool.map(collect, tasks("full", f, plan, i)))
                if evidence(data) != rows[i]["outcomes"]:
                    raise ValueError("unmatched forks")
                info = local(net, data, states, arm == "full")
                info["origin"] = digest(f / "scratch.pt")
                doc["checkpoints"][arm + str(i)] = info
                print(arm, i, info["influence"], flush=True)
    Path("results/graph75-gradient.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
