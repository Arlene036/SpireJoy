"""Two joint PPO updates sets, each with one residual and two prior coefficients."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256

from compass_data import COVERAGE, dataset
from compass_trial import ARMS, ROOT
from pulse_reward import REFERENCE
from soft_fit import actor_files
from switch_collect import ALT
from switch_fit import restore
from tempo_data import SEED, ppo_targets
from tempo_fit import MAX_KL, PPO_STEPS, preferences
from tempo_reward import KNOTS
from v9_collect import ACTOR, digest

STEPS = 120
RATE = 0.0015
L2 = 0.06


def manifest():
    return {
        "checkpoint": digest(ALT / "joint.pt"),
        "simulator": digest(ACTOR),
        "coverage": digest(COVERAGE),
        "tempo": digest(KNOTS),
        "pulse": digest(REFERENCE),
        "steps": STEPS,
        "ppo": PPO_STEPS,
        "rate": RATE,
        "regularizer": L2,
        "rank_quality": 0.65,
    }


def validated(label, *, root=ROOT, arms=ARMS, config=manifest):
    folder = root / label
    d = json.loads((folder / "summary.json").read_text())
    objective, beta = arms[label]
    if (
        d["label"] != label
        or d["objective"] != objective
        or d["retention"] != beta
        or d["alpha"] != (0 if objective == "win" else 0.8)
        or d["config"] != config()
        or d["reference"] != digest(REFERENCE)
        or d["actors"] != [digest(p) for p in actor_files(folder)]
        or d["rank"]["last"]["step"] != STEPS
        or len(d["updates"]) != PPO_STEPS
        or any(
            x["ppo"]["draws"] != d["training"]["draws"]
            or not -1e-6 <= x["shift"]["kl"] <= MAX_KL
            for x in d["updates"]
        )
    ):
        raise ValueError("stale or incomplete fit")
    return d


def penalty(delta, mask):
    """Only within-menu changes matter. Give all menus equal weight."""
    clean = delta.masked_fill(~mask, 0)
    count = mask.sum(1)
    center = clean.sum(1) / count
    return (
        (clean - center[:, None]).square().masked_fill(~mask, 0).sum(1) / count
    ).mean()


def residual(forward, head, mask, n, pairs):
    import torch

    head.requires_grad_(False)
    out = head.out
    out.weight.requires_grad_(True)
    with torch.no_grad():
        out.weight.zero_()
        out.bias.zero_()
    ids, a, b, w = [
        torch.tensor(x, dtype=t)
        for x, t in zip(
            zip(*pairs, strict=True), [torch.long] * 3 + [out.weight.dtype], strict=True
        )
    ]
    opt = torch.optim.Adam([out.weight], lr=RATE)
    hist = []
    for j in range(STEPS + 1):
        delta = forward()
        rank = (w * torch.nn.functional.softplus(delta[ids, b] - delta[ids, a])).sum()
        guard = penalty(delta[n:], mask[n:])
        loss = rank + L2 * guard
        if not torch.isfinite(loss):
            raise ValueError("non-finite ranking update")
        if j in (0, STEPS):
            hist.append(
                {
                    "step": j,
                    "loss": float(loss.detach()),
                    "rank": float(rank.detach()),
                    "guard_variance": float(guard.detach()),
                }
            )
        if j < STEPS:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([out.weight], 1, error_if_nonfinite=True)
            opt.step()
    return delta.detach(), {
        "initial": hist[0],
        "last": hist[-1],
        "params": out.weight.numel(),
        "correction": sha256(out.weight.detach().numpy().tobytes()).hexdigest(),
    }


def measure(z, z0):
    p = z0.softmax(1)
    best = z.argmax(1)
    return {
        "n": len(z),
        "changed": int((best != z0.argmax(1)).sum()),
        "low_prior": int((p.gather(1, best[:, None]) < 0.01).sum()),
        "mean_tv": float(0.5 * (z.softmax(1) - p).abs().sum(1).mean()),
    }


def train(model, opt, sample, objective):
    from v9_train import merge, post_menu, ppo

    groups = ppo_targets(model, sample, objective)
    menus = [
        (k, r, None)
        for (k, t, _), xs in groups.items()
        if not t
        for r in xs
        if r["dtype"] == 10 and r["n_classes"] > 1
    ]
    updates = []
    for step in range(PPO_STEPS):
        log = ppo(model, groups, 0.0 if objective == "win" else 0.8, replay=step > 0)
        norm = merge(model, opt, {})["pre_clip"]
        shift = post_menu(model, menus)
        if not -1e-6 <= shift["kl"] <= MAX_KL:
            raise ValueError("PPO KL limit")
        updates.append({"ppo": log, "pre_clip": norm, "shift": shift})
        print(objective, step + 1, shift, flush=True)
    return updates


def fit(data, objective, *, root=ROOT, arms=ARMS, config=manifest, project="compass"):
    def validate(k):
        return validated(k, root=root, arms=arms, config=config)

    import torch

    labels = [k for k, v in arms.items() if v[0] == objective]
    if not labels:
        raise ValueError("unknown PPO objective")
    root.mkdir(exist_ok=True, parents=True)
    sample, menus, guards, info = data
    if all((root / k / "summary.json").exists() for k in labels):
        if any(validate(k)["training"] != info for k in labels):
            raise ValueError("different sample")
        return
    torch.manual_seed(SEED)
    model, opt = restore()
    updates = train(model, opt, sample, objective)
    export_rank(
        model,
        opt,
        updates,
        menus,
        guards,
        info,
        objective,
        root=root,
        arms=arms,
        config=config,
        project=project,
    )


def export_rank(
    model, opt, updates, menus, guards, info, objective, *, root, arms, config, project
):
    import torch

    from match_rank import cache

    labels = [k for k, v in arms.items() if v[0] == objective]
    n = len(menus)
    draft = deepcopy(model)
    head = draft.base.head_ooc
    head.out = draft.draft_out
    del draft.draft_out
    start = deepcopy(head.out.state_dict())
    forward, z0, mask = cache(draft, [r[3] for r in menus] + guards)
    pairs, profile = preferences(menus, objective)
    delta, rank = residual(forward, head, mask, n, pairs)
    dw = head.out.weight.detach().clone()
    common = root / ("joint-" + objective + ".pt")
    torch.save(
        {"model": model.state_dict(), "optimizer": opt.state_dict(), "correction": dw},
        common,
    )
    for label in labels:
        beta = arms[label][1]
        with torch.no_grad():
            head.out.weight.copy_(beta * start["weight"] + dw)
            head.out.bias.copy_(beta * start["bias"])
            z = forward()
            if not torch.equal(z.isfinite(), mask) or not torch.allclose(
                z[mask], (beta * z0 + delta)[mask], rtol=1e-5, atol=1e-4
            ):
                raise ValueError("exported readout does not match prior plus residual")
            checks = {"forks": measure(z[:n], z0[:n]), "guards": measure(z[n:], z0[n:])}
        folder = root / label
        folder.mkdir(parents=True, exist_ok=True)
        files = actor_files(folder)
        for j, combat in enumerate((False, True)):
            model.export(files[j], combat, project + "-" + objective)
        draft.export(files[2], False, project + "-" + label + "-draft")
        result = {
            "label": label,
            "objective": objective,
            "retention": beta,
            "alpha": 0.0 if objective == "win" else 0.8,
            "config": config(),
            "reference": digest(REFERENCE),
            "training": info,
            "updates": updates,
            "rank": {**rank, "comparisons": profile},
            "checks": checks,
            "actors": [digest(f) for f in files],
        }
        tmp = folder / "summary.tmp"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(folder / "summary.json")
        print(label, rank, checks, flush=True)
        validated(label, root=root, arms=arms, config=config)


def check_pairs():
    meta = {k: validated(k) for k in ARMS}
    for key in ("win", "rules"):
        a, b = meta[key], meta["weak_" + key]
        if (
            a["training"] != meta["win"]["training"]
            or a["training"] != b["training"]
            or a["rank"] != b["rank"]
            or a["updates"] != b["updates"]
            or a["actors"][:2] != b["actors"][:2]
            or a["actors"][2] == b["actors"][2]
        ):
            raise ValueError("mismatched retention pair")
    return meta


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    data = dataset()
    print("data", json.dumps(data[-1]), flush=True)
    for k in ("win", "tempo"):
        fit(data, k)
    check_pairs()
