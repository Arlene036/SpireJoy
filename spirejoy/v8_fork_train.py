"""Learn from paired terminal outcomes and autonomous actions after the fork."""

import argparse
import json
from copy import deepcopy
from itertools import chain

import numpy as np
import torch
from torch.nn import functional as F

from v8_collect import ROLES, digest
from v8_fork import PILOT, ROOT, weights
from v8_fork_data import coverage, practice_episodes, runs, strict_pairs
from v8_model import Joint, array, pack, read_policy
from v8_train import accumulate, episode_table, finish_step, prepare, update

COEF = 0.2
LR = 3e-5


def parent():
    model = Joint()
    state = torch.load(PILOT / "joint.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(state["model"])
    for k, file in enumerate(weights("parent")):
        network, _ = read_policy(file)
        for name, w in network.state_dict().items():
            key = "base." + name
            if not k and name.startswith("blocks.3."):
                key = "build_last." + name.removeprefix("blocks.3.")
            if not k and name.startswith("norm."):
                key = "build_norm." + name.removeprefix("norm.")
            if not torch.equal(w, state["model"][key]):
                raise ValueError("Rollout weights do not match the training checkpoint")
    opt = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-5)
    opt.load_state_dict(state["optimizer"])
    for group in opt.param_groups:
        group["lr"] = LR
    return model, opt


def rank_loss(z, pairs):
    if not pairs:
        return z[:0].sum()
    a, b = zip(*pairs, strict=True)
    return F.softplus(z[list(b)] - z[list(a)]).mean()


def rank_gradient(model, menus):
    # Average first within menu, then within character. Ambiguous menus have no gradient.
    total = 0.0
    for role in ROLES:
        use = [m for m in menus if m["role"] == role and strict_pairs(m["outcomes"])]
        for m in use:
            z = model(pack([array(m["root"])]), False)[0][0]
            term = rank_loss(z, strict_pairs(m["outcomes"])) / (len(ROLES) * len(use))
            total += term.item()
            (COEF * term).backward()
    return total


@torch.no_grad()
def menu_eval(model, menus):
    report = {}
    for role in ROLES:
        n = flips = correct = pairs = 0
        selected = []
        gaps = []
        for m in menus:
            if m["role"] != role:
                continue
            z = model(pack([array(m["root"])]), False)[0][0].numpy()
            y = m["outcomes"]
            chosen = z.argmax()
            n += 1
            flips += int(chosen != np.argmax(m["root"]["logits"]))
            selected.append(float(y[:, chosen].mean()))
            for i, j in strict_pairs(y):
                pairs += 1
                correct += int(z[i] > z[j])
                gaps.append(float(z[i] - z[j]))
        report[role] = {
            "menus": n,
            "top1_changes": flips,
            "strict_pairs": pairs,
            "correct": correct,
            "mean_margin": sum(gaps) / pairs if pairs else None,
            "parent_suffix_win_at_chosen_action": sum(selected) / n if n else None,
        }
    return report


def provenance():
    return {
        "pilot": digest(PILOT / "joint.pt"),
        "collection": digest(ROOT / "sample" / "manifest.json"),
    }


def practice():
    model, opt = parent()
    # Practice groups are fixed by start and act prior to simulation.
    rows, table, wins = episode_table(
        practice_episodes(runs("train", practice_only=True))
    )
    print("practice decisions", len(rows), "wins", wins, flush=True)
    groups, replay = prepare(model, rows, table, tie_tolerance=1e-4)
    first = update(model, groups, opt, 1)
    print("practice step", first, flush=True)
    sums = accumulate(model, groups, opt, 2)
    # Keep an exact common point for the PPO-only and PPO + fork updates.
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "sums": sums,
            "grad": {k: p.grad for k, p in model.named_parameters()},
            "info": {
                "replay": replay,
                "practice_wins": wins,
                "first": first,
                "practice_actions": len(rows),
                "lr": LR,
                "rank_coef": COEF,
            },
            "provenance": provenance(),
        },
        ROOT / "common.pt",
    )
    print("cached common PPO gradient", flush=True)


def restore():
    state = torch.load(ROOT / "common.pt", weights_only=True, map_location="cpu")
    if state["provenance"] != provenance():
        raise ValueError("Parent or data changed")
    model = Joint()
    model.load_state_dict(state["model"])
    opt = torch.optim.Adam(model.parameters())
    opt.load_state_dict(state["optimizer"])
    for k, p in model.named_parameters():
        p.grad = state["grad"][k]
    return model, opt, state


def fit():
    train = list(runs("train"))
    valid = list(runs("validation"))
    print("closed panels", coverage(train), coverage(valid), flush=True)
    base, _ = parent()
    with torch.no_grad():
        err = 0.0
        for m in chain(train, valid):
            z = base(pack([array(m["root"])]), False)[0][0]
            ref = torch.tensor(m["root"]["logits"])
            if z.shape != ref.shape or z.argmax() != ref.argmax():
                raise ValueError("Root action mismatch")
            err = max(err, (z - ref).abs().max().item())
    if err > 0.003:
        raise ValueError("Root logits do not replay")
    control, control_opt, cs = restore()
    only = finish_step(control, control_opt, cs["sums"])
    model, opt, state = restore()
    gradient = {
        k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None
    }
    rank = rank_gradient(model, train)
    influence = {
        k: (p.grad - gradient[k]).norm().item()
        for k, p in model.named_parameters()
        if k in gradient
    }
    second = finish_step(model, opt, state["sums"])
    report = deepcopy(state["info"])
    report.update(
        root_error=err,
        ppo_only=only,
        second=second,
        ranking_loss=rank,
        ranking_gradient_l2=sum(v * v for v in influence.values()) ** 0.5,
    )
    for split, menus in [("train", train), ("validation", valid)]:
        report[split] = {
            k: menu_eval(m, menus)
            for k, m in [("parent", base), ("ppo_only", control), ("fork", model)]
        }
    for combat, name in ((False, "build"), (True, "combat")):
        control.export(ROOT / ("ppo_" + name + ".e2ew"), combat, variant="v8-ppo-only")
        model.export(ROOT / (name + ".e2ew"), combat, variant="v8-fork")
    torch.save(
        {"model": model.state_dict(), "optimizer": opt.state_dict(), "report": report},
        ROOT / "joint.pt",
    )
    (ROOT / "training.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "rank",
        rank,
        "gradient",
        report["ranking_gradient_l2"],
        "validation",
        report["validation"],
        flush=True,
    )


def match_norm(model, before):
    """Cap the extra rank gradient by the norm of this panel's PPO gradient."""
    params = [(p, before[k]) for k, p in model.named_parameters() if k in before]
    base = sum(float(q.square().sum()) for p, q in params) ** 0.5
    extra = sum(float((p.grad - q).square().sum()) for p, q in params) ** 0.5
    scale = min(1.0, base / max(1.0e-12, extra))
    for p, q in params:
        p.grad.copy_(q + scale * (p.grad - q))
    return {
        "ppo_norm": base,
        "weighted_rank_norm": extra,
        "scale": scale,
        "coefficient": COEF * scale,
    }


def balance():
    # A post-hoc sensitivity test. Reuse the exact same common PPO gradient.
    model, opt, state = restore()
    train = list(runs("train"))
    before = {
        k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None
    }
    loss = rank_gradient(model, train)
    result = match_norm(model, before)
    result["rank_loss"] = loss
    result["second"] = finish_step(model, opt, state["sums"])
    result["train"] = menu_eval(model, train)
    result["validation"] = menu_eval(model, list(runs("validation")))
    for combat, name in ((False, "build"), (True, "combat")):
        model.export(
            ROOT / ("balanced_" + name + ".e2ew"), combat, variant="v8-balanced"
        )
    torch.save(
        {"model": model.state_dict(), "optimizer": opt.state_dict(), "report": result},
        ROOT / "balanced.pt",
    )
    (ROOT / "balance.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("matched rank scale", result["scale"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["practice", "fit", "balance"])
    args = parser.parse_args()
    torch.manual_seed(81011)
    torch.set_num_threads(3)
    if args.phase == "practice":
        practice()
    elif args.phase == "fit":
        fit()
    else:
        balance()
