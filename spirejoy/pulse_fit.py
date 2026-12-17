"""Fit both terminal objectives on the same menu sweeps. No human decisions."""

import json
from pathlib import Path

import numpy as np

from pulse_reward import REFERENCE, Pulse
from v9_collect import ACTOR, PARENT, ROLES, collect, digest, train_starts, weights
from vector_pilot import SOURCE, inputs
from video_rules_audit import check_manifest

ROOT = Path("runs/pulse")
SWEEP = ROOT / "sweep0"
STARTS = range(96710000, 96710032)
EVAL = range(96720000, 96720048)
ARMS = {"win": 0.0, "pulse": 0.8}
SEED = STARTS.start
LR = 0.00012
EPOCHS = 3


def credits(grid, alpha):
    """Continuous within-menu advantage. Unreplicated estimates get less weight."""
    n, k, channels = grid.shape
    if (
        n not in (1, 4)
        or channels != 2
        or k < 1
        or not np.isfinite(grid).all()
        or not (0 <= alpha <= 1)
    ):
        raise ValueError("bad menu")
    utility = grid @ np.array([1 - alpha, alpha])
    centered = utility - utility.mean(1, keepdims=True)
    return n / (n + 2) * centered.mean(0)


def fork_gradient(model, menus, alpha, first):
    from collections import Counter

    import torch

    from v8_model import pack
    from v8_train import chunks
    from v9_train import checked_forward

    info = Counter()
    terms = []
    for role in ROLES:
        rows = []
        for who, r, grid in menus:
            if who != role:
                continue
            adv = credits(grid, alpha)
            rows.append(dict(r, credit=adv))
            info["menus"] += 1
            info["nonzero"] += int(np.ptp(adv) > 1e-9)
            info["all_win_with_signal"] += int(
                grid[:, :, 0].all() and np.ptp(adv) > 1e-9
            )
        for batch in chunks(rows):
            if first:
                z, _, _ = checked_forward(model, batch, False, info)
            else:
                z, _, _ = model(pack(batch), False)
            lp = z.log_softmax(-1)
            for row, scores in zip(batch, lp, strict=True):
                gap = torch.as_tensor(row["credit"], dtype=z.dtype)
                # Only legal actions, no normalization by a tiny outcome spread.
                term = -(scores[: len(gap)] * gap).mean()
                if "menu_mass" in row:
                    terms.append(term * row["menu_mass"] / len(ROLES))
                else:
                    terms.append(term / (len(ROLES) * len(rows)))
    if not terms:
        return {}, dict(info)
    loss = torch.stack(terms).sum()
    info["loss"] = float(loss.detach())
    grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
    return {
        k: g
        for (k, _), g in zip(model.named_parameters(), grads, strict=True)
        if g is not None
    }, dict(info)


def batch(model, n, *, sweep=SWEEP, scorer=Pulse, loader=None):
    from v9_train import prepare

    reader = {} if loader is None else {"loader": loader}

    if n not in (8, len(STARTS)):
        raise ValueError("choose a smoke or full batch")
    metadata = check_manifest(sweep, "sweep", STARTS)
    if metadata[1:] != [digest(f) for f in weights(PARENT)]:
        raise ValueError("incorrect sweep policy")
    tasks = [(role, i, sweep / f"{role}-{i}.gz") for i in STARTS[:n] for role in ROLES]
    # Same behavior checkpoint for both sources. Keep the main and continuation
    # samples balanced. Do not treat forced actions as on-policy PPO samples.
    scoring = {k: scorer(k) for k in ROLES}
    old, roots, counts = prepare(
        inputs(), model, None, SEED, 12, taste=scoring, complete_return=True, **reader
    )
    extra, menus, totals = prepare(
        tasks,
        model,
        None,
        SEED + 1,
        12,
        taste=scoring,
        sweep=True,
        complete_return=True,
        **reader,
    )
    for k in old:
        old[k].extend(extra[k])
    schedule = sweep / "roots.json"
    return (
        old,
        roots + menus,
        {
            "old": counts,
            "sweep": totals,
            "original": check_manifest(SOURCE, "train", train_starts(0, 0)),
            "new": metadata,
            **({"roots_sha256": digest(schedule)} if schedule.is_file() else {}),
        },
    )


def train(
    smoke=False,
    *,
    sweep=SWEEP,
    root=ROOT,
    version="pulse-1",
    scorer=Pulse,
    arms=tuple(ARMS),
    prepare_data=batch,
):
    from time import monotonic

    import torch

    from v9_train import merge, post_menu, ppo, restore

    out = root / "smoke" if smoke else root
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    data, menus, counts = prepare_data(
        restore(PARENT)[0], 8 if smoke else len(STARTS), sweep=sweep, scorer=scorer
    )
    print("batch", counts, flush=True)
    for name in arms:
        alpha = ARMS[name]
        folder = out / name
        if (folder / "summary.json").exists():
            raise FileExistsError(folder)
        start = monotonic()
        model, opt = restore(PARENT)
        for group in opt.param_groups:
            group["lr"] = LR
        epochs = []
        for i in range(1 if smoke else EPOCHS):
            grad, fork = fork_gradient(model, menus, alpha, first=i == 0)
            update = ppo(model, data, alpha, replay=i > 0)
            diag = merge(model, opt, grad)
            shift = post_menu(model, menus)
            epochs.append(
                {"ppo": update, "fork": fork, "gradient": diag, "shift": shift}
            )
            print(name, i + 1, shift, round(monotonic() - start, 1), flush=True)
            if shift["kl"] > 0.02:
                break
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": model.state_dict(), "optimizer": opt.state_dict()},
            folder / "joint.pt",
        )
        for j, p in enumerate(weights(folder)):
            model.export(p, bool(j), version + "-" + name)
        summary = {
            "arm": name,
            "alpha": alpha,
            "lr": LR,
            "reference": digest(REFERENCE),
            "seed": SEED,
            "training": counts,
            "epochs": epochs,
            "actors": [digest(p) for p in weights(folder)],
            "seconds": monotonic() - start,
            "smoke": smoke,
            "scorer": scorer.__name__,
        }
        tmp = folder / "tmp.json"
        tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
        tmp.replace(folder / "summary.json")


def evaluate(name, jobs, *, root=ROOT, actor=ACTOR):
    folder = root / name
    summary = json.loads((folder / "summary.json").read_text())
    if (
        summary["smoke"]
        or summary["arm"] != name
        or summary["alpha"] != ARMS[name]
        or summary["actors"] != [digest(f) for f in weights(folder)]
    ):
        raise ValueError("bad evaluation checkpoint")
    collect(root / ("eval-" + name), weights(folder), EVAL, "eval", jobs, actor=actor)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("collect", "train", "smoke", *ARMS))
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    if args.stage == "collect":
        collect(SWEEP, weights(PARENT), STARTS, "sweep", args.jobs)
    elif args.stage in ARMS:
        evaluate(args.stage, args.jobs)
    else:
        train(smoke=args.stage == "smoke")
