"""Joint terminal PPO followed by a constrained head trained on actual option pairs."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from itertools import combinations

import numpy as np

from pulse_reward import REFERENCE
from soft_fit import actor_files
from switch_collect import ALT
from switch_fit import restore
from tempo_data import SAMPLES, SEED, STRATA, collect_sample, ppo_targets
from tempo_reward import KNOTS
from tempo_trial import ARMS, ROOT
from v9_collect import ACTOR, ROLES, digest

PPO_STEPS = 3
DRAFT_STEPS = 120
MAX_TV = 0.18
MAX_KL = 0.03


def config():
    return {
        "base": digest(ALT / "joint.pt"),
        "collector": digest(ACTOR),
        "pulse": digest(REFERENCE),
        "tempo": digest(KNOTS),
        "seed": SEED,
        "draws_per_stratum": SAMPLES,
        "ppo_steps": PPO_STEPS,
        "steps": DRAFT_STEPS,
        "kl": MAX_KL,
        "tv": MAX_TV,
        "guard_penalty": 0.15,
        "rank_mix": 0.65,
        "alpha": 0.8,
        "head_lr": 0.0008,
    }


def comparisons(grid, channel):
    """Net evidence per pair, averaged over matched continuation streams.

    Outcome and quality have separate channels. No comparison between
    unconditional quality on a loss and the quality of a victory.
    """
    if (
        grid.ndim != 3
        or grid.shape[2] != 3
        or not np.isfinite(grid).all()
        or channel not in (0, 1, 2)
        or len(grid) == 0
    ):
        raise ValueError("invalid preference grid")
    if (
        not np.isin(grid[:, :, 0], [0, 1]).all()
        or (grid < 0).any()
        or (grid > grid[:, :, :1]).any()
    ):
        raise ValueError("bad terminal scores")
    n = grid.shape[1]
    for a, b in combinations(range(n), 2):
        diff = grid[:, a, channel] - grid[:, b, channel]
        if channel:
            diff = diff * grid[:, a, 0] * grid[:, b, 0]
        v = float(diff.mean()) / (n * (n - 1) / 2)
        if v:
            yield (a, b, v) if v > 0 else (b, a, -v)


def preferences(menus, label):
    """Balance each channel by character and reached act, never by card."""
    rank_mix = 0 if label == "win" else config()["rank_mix"]
    rows = []
    profile = {}
    for channel, budget in [
        (0, 1 - rank_mix),
        (2 if label in ("tempo", "cascade", "reprise", "duet") else 1, rank_mix),
    ]:
        if not budget:
            continue
        terms = []
        mass = Counter()
        for i, (role, act, _, _, grid, _) in enumerate(menus):
            for good, bad, w in comparisons(grid, channel):
                terms.append((i, good, bad, w, (role, act)))
                mass[role, act] += w
        if {role for role, _ in mass} != set(ROLES):
            raise ValueError("missing role")
        acts = Counter(k for k, _ in mass)
        for i, a, b, w, cell in terms:
            weight = budget * w / (mass[cell] * len(ROLES) * acts[cell[0]])
            rows.append((i, a, b, weight))
        profile["quality" if channel else "wins"] = {
            "menus": len({t[0] for t in terms}),
            "terms": len(terms),
            "mass": budget,
            "cells": {
                f"{r}-{act}": n for (r, act), n in Counter(t[-1] for t in terms).items()
            },
        }
    if not np.isclose(sum(p[-1] for p in rows), 1):
        raise ValueError("preference mass")
    return rows, profile


def specialize(model, menus, guards, label, *, steps=DRAFT_STEPS):
    import torch

    from match_rank import cache

    draft = deepcopy(model)
    head = draft.base.head_ooc
    head.out = draft.draft_out
    del draft.draft_out
    n = len(menus)
    forward, z0, mask = cache(draft, [r[3] for r in menus] + guards)
    if len(guards) < 1:
        raise ValueError("need guard menus")
    target, info = preferences(menus, label)
    i, a, b, w = [
        torch.tensor(x, dtype=d)
        for x, d in zip(
            zip(*target, strict=True), [torch.long] * 3 + [z0.dtype], strict=True
        )
    ]
    ref = z0.softmax(1)
    old = z0.log_softmax(1).masked_fill(~mask, 0)
    c = config()
    opt = torch.optim.Adam(head.parameters(), lr=c["head_lr"])
    logs = []
    best = None
    for step in range(steps + 1):
        z = forward()
        lp = z.log_softmax(1).masked_fill(~mask, 0)
        rank = (w * torch.nn.functional.softplus(z[i, b] - z[i, a])).sum()
        kl = (ref * (old - lp)).sum(1)[n:].mean()
        loss = rank + c["guard_penalty"] * kl
        if not torch.isfinite(loss):
            raise ValueError("non-finite head loss")
        with torch.no_grad():
            dist = (z.softmax(1) - ref).abs().sum(1) / 2
            row = {
                "step": step,
                "loss": float(loss),
                "rank": float(rank),
                "guard_kl": float(kl),
                "guard_tv": float(dist[n:].mean()),
                "train_changed": int((z[:n].argmax(1) != z0[:n].argmax(1)).sum()),
                "guard_changed": int((z[n:].argmax(1) != z0[n:].argmax(1)).sum()),
                "beyond_1pct": int(
                    (ref[:n].gather(1, z[:n].argmax(1, keepdim=True)) < 0.01).sum()
                ),
            }
            logs.append(row)
            if row["guard_tv"] <= MAX_TV and (
                best is None or row["loss"] < best["loss"]
            ):
                best = row
                saved = deepcopy(head.state_dict())
        if step < steps:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
    if best is None:
        raise ValueError("no feasible step")
    head.load_state_dict(saved)
    return draft, {
        "params": sum(p.numel() for p in head.parameters()),
        "initial": logs[0],
        "end": logs[-1],
        "chosen": best,
        "comparisons": info,
    }


def validated(label):
    path = ROOT / label
    d = json.loads((path / "summary.json").read_text())
    if (
        label not in ARMS
        or d["label"] != label
        or d["config"] != config()
        or d["reference"] != digest(REFERENCE)
        or d["actors"] != [digest(f) for f in actor_files(path)]
        or d["training"]["draws"] != SAMPLES * len(STRATA) * len(ROLES) * 2
        or len(d["updates"]) != PPO_STEPS
        or any(
            row["ppo"]["draws"] != d["training"]["draws"]
            or not -1e-6 <= row["shift"]["kl"] <= MAX_KL
            for row in d["updates"]
        )
        or not 0 <= d["rank"]["chosen"]["guard_tv"] <= MAX_TV
    ):
        raise ValueError("invalid fitted policy")
    return d


def fit(dataset, label):
    import torch

    from v9_train import merge, post_menu, ppo

    sample, menus, guards, info = dataset
    folder = ROOT / label
    if (folder / "summary.json").exists():
        d = validated(label)
        if info != d["training"]:
            raise ValueError("changed sample")
        return d
    torch.manual_seed(SEED)
    model, opt = restore()
    groups = ppo_targets(model, sample, label)
    held = [
        (k, r, None)
        for (k, t, _), xs in groups.items()
        if not t
        for r in xs
        if r["dtype"] == 10 and r["n_classes"] > 1
    ]
    alpha = 0.0 if label == "win" else config()["alpha"]
    logs = []
    for step in range(PPO_STEPS):
        p = ppo(model, groups, alpha, replay=step > 0)
        u = merge(model, opt, {})
        shift = post_menu(model, held)
        print(label, step + 1, shift, flush=True)
        if not -1e-6 <= shift["kl"] <= MAX_KL:
            raise ValueError("PPO KL budget exceeded")
        logs.append({"ppo": p, "shift": shift, "pre_clip": u["pre_clip"]})
    draft, rank = specialize(model, menus, guards, label)
    print(label, rank["chosen"], flush=True)
    folder.mkdir(exist_ok=True, parents=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "specialist": draft.base.head_ooc.state_dict(),
        },
        folder / "joint.pt",
    )
    paths = actor_files(folder)
    tag = "tempo-" + label
    model.export(paths[0], False, tag)
    model.export(paths[1], True, tag)
    draft.export(paths[2], False, tag + "-draft")
    d = {
        "label": label,
        "alpha": alpha,
        "config": config(),
        "reference": digest(REFERENCE),
        "training": info,
        "updates": logs,
        "rank": rank,
        "actors": [digest(f) for f in paths],
        "held": len(held),
    }
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False))
    tmp.replace(folder / "summary.json")
    return validated(label)


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("label", choices=["all", *ARMS])
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    data = collect_sample()
    print("dataset", data[-1], flush=True)
    for label in ARMS if a.label == "all" else [a.label]:
        fit(data, label)
