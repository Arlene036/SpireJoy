"""Rank the deployment logits, including trainable mixing of public state and offer."""

import json
from copy import deepcopy
from pathlib import Path

from compass_fit import measure
from duet_data import complete, training
from duet_joint import OBJECTIVES, checkpoint, config, load
from duet_trial import NEW, ROOT
from soft_fit import actor_files
from tempo_data import SEED
from tempo_fit import preferences
from v9_collect import digest

RANK = 4
STEPS = 64
RATE = 0.003
SCALE = 0.5
KL = 0.35
TV = 0.20


def manifest():
    return {
        "rank": RANK,
        "steps": STEPS,
        "rate": RATE,
        "scale": SCALE,
        "kl": KL,
        "tv": TV,
        "config": config(),
        "head": digest(Path(__file__)),
    }


def validated(label):
    if label not in NEW:
        raise ValueError(label)
    folder = ROOT / label
    meta = json.loads((folder / "summary.json").read_text())
    if (
        meta["label"] != label
        or meta["objective"] != OBJECTIVES[label]
        or meta["head"] != manifest()
        or meta["actors"] != list(map(digest, actor_files(folder)))
        or meta["ppo"] != digest(checkpoint(label))
        or meta["rank"]["selected"]["tv"] > TV
        or meta["training"]["menus"] != 307
        or meta["training"]["options"] != 1234
        or len(meta["updates"]) != 3
        or meta["rank"]["final"]["step"] != STEPS
    ):
        raise ValueError("stale or invalid Duet weights")
    return meta


def adapt(head):
    """Two low-rank weight changes, folded back before export."""
    import torch
    from torch.nn.utils import parametrize

    class Update(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.a = torch.nn.Parameter(
                torch.randn(RANK, w.shape[1]) / w.shape[1] ** 0.5
            )
            self.b = torch.nn.Parameter(torch.zeros(w.shape[0], RANK))

        def forward(self, weight):
            return weight + self.b @ self.a

    head.requires_grad_(False)
    with torch.no_grad():
        head.out.weight.mul_(SCALE)
        head.out.bias.mul_(SCALE)
    head.out.weight.requires_grad_(True)
    for layer in (head.opt, head.state):
        parametrize.register_parametrization(layer, "weight", Update(layer.weight))
    return [p for p in head.parameters() if p.requires_grad]


def fold(head):
    from torch.nn.utils import parametrize

    for layer in (head.opt, head.state):
        parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)


def learn(forward, head, z0, mask, n, terms):
    import torch

    if not (0 < n < len(mask) and mask.any(1).all() and terms):
        raise ValueError("need training and regularization menus")
    idx, a, b, w = [
        torch.tensor(xs, dtype=d)
        for xs, d in zip(
            zip(*terms, strict=True),
            (torch.long, torch.long, torch.long, z0.dtype),
            strict=True,
        )
    ]
    if (
        idx.min() < 0
        or idx.max() >= n
        or a.min() < 0
        or b.min() < 0
        or not mask[idx, a].all()
        or not mask[idx, b].all()
        or (a == b).any()
        or not (w > 0).all()
        or abs(w.sum().item() - 1) > 1e-5
    ):
        raise ValueError("invalid ranking pair")
    params = adapt(head)
    opt = torch.optim.AdamW(params, lr=RATE, weight_decay=0.01)
    safe = mask[n:]
    ref = (SCALE * z0[n:]).log_softmax(1)
    p = ref.exp()
    ref = ref.masked_fill(~safe, 0)
    best = None
    hist = {}
    for step in range(STEPS + 1):
        z = forward()
        if not torch.equal(mask, z.isfinite()):
            raise ValueError("changed legal set")
        rank = (w * torch.nn.functional.softplus(z[idx, b] - z[idx, a])).sum()
        lp = z[n:].log_softmax(1).masked_fill(~safe, 0)
        kl = (p * (ref - lp)).sum(1).mean()
        loss = rank + KL * kl
        if not torch.isfinite(loss):
            raise ValueError("non-finite objective")
        with torch.no_grad():
            tv = (0.5 * (p - z[n:].softmax(1)).abs().sum(1)).mean().item()
            row = {
                "step": step,
                "loss": loss.item(),
                "rank": rank.item(),
                "kl": kl.item(),
                "tv": tv,
            }
            if step == 0:
                if not torch.allclose(z[mask], (SCALE * z0)[mask], atol=1e-5):
                    raise ValueError("unverified initial policy")
                hist["initial"] = row
            if tv <= TV and (best is None or row["loss"] < hist["selected"]["loss"]):
                hist["selected"] = row
                best = deepcopy(head.state_dict())
            if step == STEPS:
                hist["final"] = row
                break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        head.load_state_dict(best)
        before = forward()
        fold(head)
        z = forward()
        if not torch.allclose(z, before, atol=1e-5):
            raise ValueError("folding changed logits")
    hist["learnable"] = sum(p.numel() for p in params)
    hist["training"] = measure(z[:n], z0[:n])
    hist["guard"] = measure(z[n:], z0[n:])
    return hist


def fit(label, menus, guards, info, suffix):
    import torch

    from match_rank import cache
    from switch_fit import restore

    state = load(label, info)
    model, _ = restore()
    model.load_state_dict(state["model"])
    model.eval()
    draft = deepcopy(model)
    head = draft.base.head_ooc
    head.out = draft.draft_out
    del draft.draft_out
    forward, z0, mask = cache(draft, [r[3] for r in menus] + guards)
    pairs, profile = preferences(menus, OBJECTIVES[label])
    torch.manual_seed(SEED)
    stats = learn(forward, head, z0, mask, len(menus), pairs)
    folder = ROOT / label
    folder.mkdir(exist_ok=True)
    files = actor_files(folder)
    model.export(files[0], False, label)
    model.export(files[1], True, label)
    draft.export(files[2], False, label + "-rank")
    meta = {
        "label": label,
        "objective": OBJECTIVES[label],
        "training": info,
        "updates": state["updates"],
        "head": manifest(),
        "ppo": digest(checkpoint(label)),
        "reference": config()["parent"]["pulse"],
        "actors": list(map(digest, files)),
        "rank": stats,
        "comparisons": profile,
        "paired": suffix,
    }
    temp = folder / "summary.tmp"
    temp.write_text(json.dumps(meta, indent=2, allow_nan=False))
    temp.replace(folder / "summary.json")
    validated(label)
    print(label, stats, flush=True)


def run():
    import torch

    torch.set_num_threads(2)
    sample, keys, base, pooled, guards, info = training()
    del sample
    menus, suffix = complete(keys, pooled)
    print("suffix", suffix, flush=True)
    for label in NEW:
        fit(label, menus, guards, info, suffix)
    from duet_review import save_menus

    save_menus(keys, base, menus, info)


if __name__ == "__main__":
    run()
