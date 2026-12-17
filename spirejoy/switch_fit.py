"""Learn a joint successor policy and a context-dependent reward-menu head.

Only post-intervention actions from the actual on-policy collector enter PPO.
Discovery streams 0..3 supply all targets. No confirmation records here.
"""

import json
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256

import numpy as np

from pulse_reward import REFERENCE, Pulse
from soft_fit import actor_files, initialize
from switch_collect import ALT, ROOT, SOURCE, TRAIN, audit_prefix, files
from switch_reward import KNOTS, Relay
from v9_collect import ACTOR, ROLES, digest, read
from v9_data import decode, load_parent, sample, strata

ARMS = {"win": (0.0, 0.0), "pulse": (0.8, 0.0), "relay": (0.8, 0.4)}
PPO_STEPS = 3
BUDGET = 120
FIT_STEPS = 48
KL_LIMIT = 0.03
TV_LIMIT = 0.12
TAU = 0.12
SEED = 96841


def config():
    return {
        "collector": digest(ACTOR),
        "source": [digest(p) for p in files()],
        "checkpoint": digest(ALT / "joint.pt"),
        "reference": digest(REFERENCE),
        "knots": digest(KNOTS),
        "ppo_steps": PPO_STEPS,
        "per_tower": BUDGET,
        "rate": [0.00006, 0.0006],
        "kl_limit": KL_LIMIT,
        "tv_limit": TV_LIMIT,
        "draft_steps": FIT_STEPS,
        "tau": TAU,
    }


def restore():
    import torch

    model, opt = initialize()
    state = torch.load(ALT / "joint.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    low, high = config()["rate"]
    for g in opt.param_groups:
        g["lr"] = low
    opt.param_groups[-1]["lr"] = high
    return model, opt


def sibling_baseline(grid, rep, action):
    """Do not use the sample's return for its own centering statistic."""
    if grid.shape[0] != 4 or rep not in range(4):
        raise ValueError("need four independent policy streams")
    return np.delete(grid[:, action], rep, axis=0).mean(0)


def menu_target(old, new, alpha):
    """Estimate action differences under the new continuation.

    Center within matched random streams. Pool policies unless their
    contrast has evidence beyond the sampling variance of that contrast.
    This shrinkage is fixed, exploratory and not a significance test.
    """
    if (
        old.shape != new.shape
        or old.ndim != 3
        or old.shape[0] != 4
        or old.shape[2] != 2
    ):
        raise ValueError("unpaired continuation returns")
    if not np.isfinite([old, new]).all() or not 0 <= alpha <= 1:
        raise ValueError("invalid returns")
    coeff = np.array([1 - alpha, alpha])
    a, b = (g @ coeff for g in (old, new))
    x, y = (r - r.mean(1, keepdims=True) for r in (a, b))
    delta = y - x
    shift = np.mean(delta.mean(0) ** 2)
    noise = delta.var(0, ddof=1).mean() / 4
    k = max(0.0, 1.0 - (noise + 0.05**2) / max(shift, 1e-12))
    streams = (x + y) / 2 + k * delta / 2
    merit = streams.mean(0)
    effect = np.mean(merit**2)
    trust = effect / (effect + streams.var(0, ddof=1).mean() / 4 + 0.05**2)
    return merit, float(trust), float(k)


def training_part(role, s, model, scorer, rng):
    import torch

    from v9_train import targets

    fn = f"{role}-{s}.gz"
    f = ROOT / "train" / fn
    src = SOURCE / fn
    states, rows, eps, grids = load_parent((role, s, f), None, taste=scorer)
    base_main, *previous = read(src)
    main, *after = read(f)
    if base_main != main or [g["fork"] for g in previous] != [g["fork"] for g in after]:
        raise ValueError("prefix or branch order changed")
    orig = {
        r["index"]: r for r in decode(src.with_suffix(".bin")) if r["index"] in grids
    }
    old = {k: np.full_like(v, np.nan) for k, v in grids.items()}
    for g in previous:
        i, _, rep, a, _ = g["fork"]
        old[i][rep, a] = g["won"], scorer.target(g)
    menus = []
    for i in grids:
        if not np.isfinite(old[i]).all() or any(
            not np.array_equal(rows[i][k], orig[i][k]) for k in rows[i]
        ):
            raise ValueError("unmatched menu or missing result")
        menus.append((role, rows[i], old[i], grids[i]))
    # Only sampling AFTER the forced action is on-policy under the successor.
    bins = strata(eps, rows)
    with torch.no_grad():
        y, adv = targets(model, states, eps, complete_return=True)
    ends = np.array([e[1] for e in eps])
    decisions = {}
    for t in (False, True):
        if not bins[t, True]:
            raise ValueError("no post-pick actions")
        decisions[t] = []
        for i in sample(bins[t, True], BUDGET, rng):
            n = int(np.searchsorted(ends, i, side="right"))
            if n == 0 or i < main["end"] or not rows[i]["sample"]:
                raise ValueError("main or intervention action leaked into PPO")
            root, _, rep, a, _ = after[n - 1]["fork"]
            grid = grids[root]
            if not np.array_equal(grid[rep, a], y[i]):
                raise ValueError("outcome changed")
            centered = y[i] - sibling_baseline(grid, rep, a)
            decisions[t].append(
                dict(
                    rows[i],
                    h=states["h"][i].copy(),
                    target=y[i],
                    adv=(adv[i] + centered) / 2,
                )
            )
    # Only public, unforced training screens beyond the PPO objective.
    anchors = [
        r
        for i, r in rows.items()
        if r["dtype"] == 10 and r["n_classes"] > 1 and i not in grids
    ]
    return decisions, menus, anchors


def batch(model, key, *, tasks=None):
    if tasks is None:
        audit_prefix("train")
        tasks = [(k, s) for s in TRAIN for k in ROLES]
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    menus = []
    guards = []
    trace = sha256()
    source = sha256()
    scorers = {k: Relay(k) if key == "relay" else Pulse(k) for k in ROLES}
    for role, s in tasks:
        data, roots, extra = training_part(role, s, model, scorers[role], rng)
        menus.extend(roots)
        guards.extend(extra)
        for t, rows in data.items():
            groups[role, t, True].extend(rows)
            for r in rows:
                trace.update(r["logits"].tobytes())
                trace.update(r["h"].tobytes())
                trace.update(bytes([r["a"]]))
        for directory in (SOURCE, ROOT / "train"):
            for ext in (".gz", ".bin", ".bin.h"):
                source.update(bytes.fromhex(digest(directory / f"{role}-{s}{ext}")))
    info = {
        "menus": len(menus),
        "options": sum(x.shape[1] for _, _, x, _ in menus),
        "starts": len(tasks),
        "anchors": len(guards),
        "draws": sum(map(len, groups.values())),
        "sample_sha256": trace.hexdigest(),
        "files_sha256": source.hexdigest(),
    }
    return groups, menus, guards, info


def specialize(model, menus, guards, alpha):
    """Clone only the draft view. Cache public features from the PPO encoder."""
    import torch

    from match_rank import cache

    draft = deepcopy(model)
    draft.base.head_ooc.out = draft.draft_out
    del draft.draft_out
    n = len(menus)
    forward, init, mask = cache(draft, [r for _, r, _, _ in menus] + guards)
    ref = init.softmax(1)
    logref = init.log_softmax(1).masked_fill(~mask, 0)
    target = init[:n].clone() / 2
    masses = Counter()
    coeff = []
    kappas = []
    for i, (role, _, old, new) in enumerate(menus):
        merit, trust, k = menu_target(old, new, alpha)
        target[i, : len(merit)] += torch.tensor(merit / TAU)
        masses[role] += trust
        coeff.append(trust)
        kappas.append(k)
    if not guards or min(masses[k] for k in ROLES) <= 0:
        raise ValueError("incomplete preference data")
    weight = torch.tensor(
        [w / (2 * masses[k]) for w, (k, *_) in zip(coeff, menus, strict=True)],
        dtype=init.dtype,
    )
    q = target.softmax(1)
    head = draft.base.head_ooc
    opt = torch.optim.Adam(head.parameters(), lr=0.0008)
    logs = []
    best = None
    for step in range(FIT_STEPS + 1):
        z = forward()
        lp = z.log_softmax(1).masked_fill(~mask, 0)
        loss_menu = -(weight * (q * lp[:n]).sum(1)).sum()
        anchor = (ref * (logref - lp)).sum(1)[n:].mean()
        loss = loss_menu + 0.4 * anchor
        if not torch.isfinite(loss):
            raise ValueError("non-finite projection loss")
        with torch.no_grad():
            tv = (z.softmax(1) - ref).abs().sum(1) / 2
            row = {
                "step": step,
                "loss": float(loss),
                "anchor_kl": float(anchor),
                "anchor_tv": float(tv[n:].mean()),
                "changed": int((init[:n].argmax(1) != z[:n].argmax(1)).sum()),
            }
            if row["anchor_tv"] <= TV_LIMIT and (
                best is None or row["loss"] < best["loss"]
            ):
                best = row
                saved = deepcopy(head.state_dict())
            logs.append(row)
        if step < FIT_STEPS:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
    if best is None:
        raise ValueError("no safe projection")
    head.load_state_dict(saved)
    info = {
        "initial": logs[0],
        "selected": best,
        "end": logs[-1],
        "informative": sum(w > 1e-10 for w in coeff),
        "shifted": sum(k > 0 for k in kappas),
        "mean_kappa": float(np.mean(kappas)),
        "trust_by_role": dict(masses),
        "parameters": sum(p.numel() for p in head.parameters()),
    }
    return draft, info


def validated(label):
    dest = ROOT / label
    desc = json.loads((dest / "summary.json").read_text())
    best = desc["fit"]["selected"]
    data = desc["training"]
    if (
        desc["config"] != config()
        or desc["label"] != label
        or desc["mix"] != list(ARMS[label])
        or len(desc["updates"]) != PPO_STEPS
        or [digest(path) for path in actor_files(dest)] != desc["actors"]
        or desc["reference"] != digest(REFERENCE)
        or data["draws"] != 2 * BUDGET * len(TRAIN) * len(ROLES)
        or any(
            x["ppo"]["draws"] != data["draws"]
            or not -1e-6 <= x["shift"]["kl"] <= KL_LIMIT
            for x in desc["updates"]
        )
        or not 0 <= best["anchor_tv"] <= TV_LIMIT
    ):
        raise ValueError("inconsistent joint learner")
    return desc


def fit(label):
    import torch

    from v9_train import merge, post_menu, ppo

    folder = ROOT / label
    if (folder / "summary.json").is_file():
        return validated(label)
    torch.manual_seed(SEED)
    model, opt = restore()
    groups, menus, anchors, info = batch(model, label)
    print(label, "data", info, flush=True)
    # Measure post-step KL only on the actual successor's unforced decisions.
    held = [
        (k, r, None)
        for (k, t, _), batch_rows in groups.items()
        if not t
        for r in batch_rows
        if r["dtype"] == 10 and r["n_classes"] > 1
    ]
    if not held:
        raise ValueError("no draft exposure")
    alpha, _ = ARMS[label]
    log = []
    for i in range(PPO_STEPS):
        report = ppo(model, groups, alpha, replay=i > 0)
        update = merge(model, opt, {})
        shift = post_menu(model, held)
        print(label, i + 1, shift, flush=True)
        if not -1e-6 <= shift["kl"] <= KL_LIMIT:
            raise ValueError("outside PPO KL budget")
        log.append({"ppo": report, "pre_clip": update["pre_clip"], "shift": shift})
    draft, chosen = specialize(model, menus, anchors, alpha)
    print(label, "projection", chosen, flush=True)
    folder.mkdir(exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "specialist": draft.base.head_ooc.state_dict(),
        },
        folder / "joint.pt",
    )
    build, combat, reward = actor_files(folder)
    tag = "switch-" + label
    model.export(build, False, tag)
    model.export(combat, True, tag)
    draft.export(reward, False, tag + "-draft")
    summary = {
        "config": config(),
        "label": label,
        "mix": list(ARMS[label]),
        "actors": [digest(f) for f in actor_files(folder)],
        "reference": digest(REFERENCE),
        "training": info,
        "draft_updates": len(held),
        "updates": log,
        "fit": chosen,
    }
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
    tmp.replace(folder / "summary.json")
    return validated(label)


if __name__ == "__main__":
    import argparse

    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=["all", *ARMS])
    a = parser.parse_args()
    torch.set_num_threads(2)
    for label in ARMS if a.label == "all" else [a.label]:
        fit(label)
