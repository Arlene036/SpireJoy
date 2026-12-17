"""Decompose Adam displacement and separate general take propensity from card ranking."""

import gzip
import json
from collections import Counter

import numpy as np
import torch

from v8_fork import TEST, path
from v8_fork_replay import screens
from v8_model import pack, read_policy
from v9_collect import ROLES, weights
from v9_train import LR, restore
from v97_run import SCALE, SOURCE
from v911_run import CONTROL, MODEL, OUT


def movement(kinds, before, after):
    """Compare the best take vs skip, and the best card conditional on taking."""
    kinds = np.asarray(kinds)
    take = kinds == 17
    skip = kinds == 18
    scores = np.stack([before, after]).astype(np.float64)
    if scores.shape != (2, len(kinds)) or not np.isfinite(scores).all():
        raise ValueError("invalid menu scores")
    if not take.any() or skip.sum() != 1 or not (take | skip).all():
        return Counter(excluded=1)
    choices = scores.argmax(1)
    card = scores[:, take]
    margin = card.max(1) - scores[:, skip].ravel()
    delta = margin[1] - margin[0]
    return Counter(
        menus=1,
        multi_card=int(take.sum() >= 2),
        take_margin_up=int(delta > 0),
        margin_shift=float(delta),
        conditional_change=int(card[0].argmax() != card[1].argmax()),
        changed=int(choices[0] != choices[1]),
        skip_to_take=int(skip[choices[0]] and take[choices[1]]),
        take_to_skip=int(take[choices[0]] and skip[choices[1]]),
    )


@torch.no_grad()
def panel(control, model, folder, name):
    nets = [read_policy(weights(p)[0])[0].eval() for p in [control, model]]
    recorded = json.loads((folder / "menus.json").read_text())
    report = {}
    for role in ROLES:
        rows = []
        for seed in TEST:
            p = path("fork", role, seed)
            with gzip.open(p) as f:
                rows.extend(screens(p.with_suffix(".screens.gz"), json.load(f)))
        rows.sort(key=lambda r: r["n_tok"])
        stats = Counter()
        for i in range(0, len(rows), 24):
            batch = rows[i : i + 24]
            pack_ = pack(batch)
            z = torch.stack([net.policy(pack_) for net in nets]).numpy()
            for j, r in enumerate(batch):
                n = r["n_classes"]
                stats.update(movement(r["cls_kind"][:n], *z[:, j, :n]))
        observed = recorded[role]["policies"][name]
        if stats["menus"] + stats["excluded"] != observed["menus"] or (
            not stats["excluded"] and stats["changed"] != observed["changed"]
        ):
            raise ValueError("menu count mismatch")
        stats["mean_margin_shift"] = stats.pop("margin_shift") / stats["menus"]
        report[role] = stats
    return report


def head(model):
    return list(model.base.head_ooc.parameters())


@torch.no_grad()
def decompose(folder, *, reset=False):
    """Exact split at the observed second moments. This is not a causal estimate."""
    initial, opt = restore(SOURCE)
    params = head(initial)
    inherited = torch.cat([opt.state[p]["exp_avg"].flatten().double() for p in params])
    start = int(opt.state[params[0]]["step"])
    if reset:
        inherited.zero_()
    old = torch.zeros_like(inherited)
    fresh = torch.zeros_like(old)
    report = []
    for epoch in range(1, 5):
        dest = folder / (f"epoch{epoch}" if epoch < 4 else "V9")
        info = json.loads((dest / "summary.json").read_text())
        if (
            info.get("reset_build_momentum", False) != reset
            or info["build_head_lr_multiplier"] != SCALE
        ):
            raise ValueError("unexpected optimizer treatment")
        current, adam = restore(dest)
        group = adam.param_groups[0]
        beta1, beta2 = group["betas"]
        step = start + epoch
        states = [adam.state[p] for p in head(current)]
        if (
            group["amsgrad"]
            or group["weight_decay"]
            or group["betas"] != opt.param_groups[0]["betas"]
            or any(int(s["step"]) != step for s in states)
        ):
            raise ValueError("unexpected Adam state")
        inherited.mul_(beta1)
        m, v = [
            torch.cat([s[k].flatten().double() for s in states])
            for k in ("exp_avg", "exp_avg_sq")
        ]
        factor = (
            -LR
            * SCALE
            / (1 - beta1**step)
            / ((v / (1 - beta2**step)).sqrt() + group["eps"])
        )
        old += factor * inherited
        fresh += factor * (m - inherited)
        actual = torch.cat(
            [
                (p.double() - q.double()).flatten()
                for p, q in zip(head(current), params, strict=True)
            ]
        )
        torch.testing.assert_close(old + fresh, actual, atol=1e-6, rtol=1e-5)
        report.append(
            {
                "epoch": epoch,
                "prior_norm": old.norm().item(),
                "new_norm": fresh.norm().item(),
                "update_norm": actual.norm().item(),
                "projection": float((old @ actual) / (actual @ actual)),
                "max_error": (actual - old - fresh).abs().max().item(),
            }
        )
    return report


def run(folder=OUT, control=CONTROL, model=MODEL, label="V9.11", *, reset=False):
    report = {
        "menus": panel(control, model, folder, label),
        "adam": decompose(folder, reset=reset),
    }
    (folder / "motion.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
