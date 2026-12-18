"""One joint V9-3 update. The learner sees only simulation data and frozen calibration."""

import json
import math
import time
from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v8_model import Joint, pack
from v8_train import behavior, chunks
from v9_collect import PARENT, ROLES, ROOT, digest, weights
from v9_data import load_parent, pairs, sample, strata

ARMS = {"V9": (0.8, 0.8), "W": (0.0, 0.0), "P": (0.8, 0.0), "F": (0.0, 0.8)}
LR = 3e-5
# 64 draws per parent, tower and source. Eight parents per role -> 4096 PPO rows.
BUDGET = 64


class Towers(Joint):
    def __init__(self):
        super().__init__()
        self.joy = deepcopy(self.values)
        for head in self.joy:
            nn.init.zeros_(head[0].weight)
            nn.init.zeros_(head[0].bias)

    def forward(self, b, combat):
        z, w, h = super().forward(b, combat)
        j = self.joy[int(combat)](h).flatten()
        return z, torch.stack((w, j), 1), h


def restore(where):
    model = Towers()
    saved = torch.load(where / "joint.pt", weights_only=True, map_location="cpu")
    if where == PARENT:
        missing, extra = model.load_state_dict(saved["model"], strict=False)
        if extra or set(missing) != {"joy." + k for k in model.joy.state_dict()}:
            raise ValueError("unexpected V8-B checkpoint")
    else:
        model.load_state_dict(saved["model"])
    opt = torch.optim.Adam(
        [p for k, p in model.named_parameters() if not k.startswith("joy.")],
        lr=LR,
        eps=1e-5,
    )
    if where == PARENT:
        opt.load_state_dict(saved["optimizer"])
    opt.add_param_group({"params": model.joy.parameters()})
    if where != PARENT:
        opt.load_state_dict(saved["optimizer"])
    for group in opt.param_groups:
        group["lr"] = LR
    return model, opt


@torch.no_grad()
def targets(model, states, episodes, lam=0.97, *, combat_lam=0.95):
    from ppo.e2e import algo

    if not 0 <= combat_lam <= 1:
        raise ValueError("invalid Combat GAE lambda")
    # Full chains use h_0 from the exact Rust forward that selected each action.
    n = len(states)
    done = np.zeros(n, bool)
    uid = np.zeros(n, np.int64)
    reward = np.zeros((n, 2))
    combat = states["tower"].astype(bool)
    for seq, (start, end, w, j, _) in enumerate(episodes):
        if start < end:
            done[end - 1] = True
            uid[start:end] = seq
            reward[end - 1] = w, j
    table = {
        "run_uid": uid,
        "t": np.arange(n),
        "done": done,
        "is_combat": combat,
        "actor": np.zeros(n, int),
        "bootstrap": np.zeros(n, bool),
    }
    y = np.empty((n, 2))
    adv = np.empty((n, 2))
    for d, heads in enumerate((model.values, model.joy)):
        values = np.empty(n)
        for t, head in enumerate(heads):
            mask = combat == t
            values[mask] = head(torch.from_numpy(states["h"][mask])).flatten().numpy()
        ret = algo.compute_returns(
            dict(table, reward=reward[:, d]), values, lam_c=combat_lam, lam_r=lam
        )
        if not ret.trained.all() or not ret.pi.all():
            raise ValueError("lost GAE rows")
        y[:, d], adv[:, d] = ret.target, ret.adv
    return y, adv


def prepare(
    tasks,
    model,
    table,
    seed,
    budget=BUDGET,
    *,
    build_lam=0.97,
    combat_lam=0.95,
    all_rewards=None,
    boss_pool="peak",
):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    menus = []
    log = Counter()
    for task in tasks:
        role = task[0]
        states, rows, eps, roots = load_parent(task, table, boss_pool=boss_pool)
        log[role + "_starts"] += 1
        log[role + "_natural_wins"] += int(eps[0][2])
        log[role + "_J"] += eps[0][3]
        log["available"] += len(states)
        log["suffixes"] += len(eps) - 1
        log["menus"] += len(roots)
        log["options"] += sum(g.shape[1] for g in roots.values())
        y, adv = targets(model, states, eps, lam=build_lam, combat_lam=combat_lam)
        for i, grid in roots.items():
            menus.append((role, rows[i], grid))
        bins = strata(eps, rows)
        start_rows = len(groups[role, False, True])
        for t in (False, True):
            for branch in (False, True):
                if not bins[t, branch]:
                    continue
                for i in sample(bins[t, branch], budget, rng):
                    r = rows[i]
                    groups[role, t, branch].append(
                        dict(
                            r,
                            target=y[i],
                            adv=adv[i],
                            h=states["h"][i].copy(),
                            suffix=branch,
                        )
                    )
        if all_rewards is not None:
            from v97_sampling import dense_rows

            mass = sum(r["dtype"] == 10 for r in groups[role, False, True][start_rows:])
            all_rewards[role].extend(dense_rows(rows, states, eps, y, adv, mass))
    # Early deaths can produce no reward screen or no battle after a late menu.
    # Fill the affected source from other parents of that role only.
    for role in ROLES:
        for t in (False, True):
            for branch in (False, True):
                b = groups[role, t, branch]
                total = log[role + "_starts"] * budget
                if not b:
                    raise ValueError("missing PPO stratum")
                if len(b) < total:
                    log["redraws"] += total - len(b)
                    b.extend(b[i] for i in rng.integers(len(b), size=total - len(b)))
    if log["Ironclad_starts"] != log["Silent_starts"]:
        raise ValueError("uneven role budget")
    return groups, menus, dict(log)


def checked_forward(model, batch, t, summary, *, replay=False):
    z, v, h = model(pack(batch), t)
    old = behavior(batch, z)
    if replay:
        # A later PPO epoch has new parameters. The original network and action
        # support are checked separately, while the saved behavior stays fixed.
        return z, v, old
    legal = torch.isfinite(old)
    with torch.no_grad():
        error = (old[legal] - z[legal]).abs().max().item()
        if not math.isfinite(error) or error > 0.003:
            raise ValueError(f"logit mismatch {error}")
        summary["max_logit_error"] = max(summary["max_logit_error"], error)
        if "h" in batch[0]:
            href = torch.from_numpy(np.stack([r["h"] for r in batch]))
            herr = (h - href).abs().max().item()
            if not math.isfinite(herr) or herr > 0.003:
                raise ValueError("state mismatch")
            summary["max_state_error"] = max(summary["max_state_error"], herr)
    return z, v, old


def behavior_logits(
    batch, z, old, temperature, *, tail=False, fixed_bias=False, reward_spread=False
):
    """Apply the same collection temperature to both policies, after logit checks."""
    if fixed_bias and not tail:
        raise ValueError("fixed exploration bias requires tail sampling")
    if reward_spread and not fixed_bias:
        raise ValueError("reward spread requires fixed exploration bias")
    heated = [
        bool(r.get("suffix")) and not r["is_combat"] and r["dtype"] == 10 for r in batch
    ]
    if tail:
        from v913_sampling import tail_logits

        if temperature != 4.0:
            raise ValueError("tail behavior requires temperature four")
        mask = torch.tensor(heated, device=z.device)[:, None]
        ref = tail_logits(old.detach())
        if fixed_bias:
            # Hold the exploration adjustment at the sampled menu's reference scores.
            if reward_spread:
                from v915_spread import reward_shift

                shift = reward_shift(z, old)
            else:
                valid = torch.isfinite(old)
                shift = z.masked_fill(~valid, 0) - old.detach().masked_fill(~valid, 0)
            current = ref + shift / temperature
        else:
            current = tail_logits(z)
        return (
            torch.where(mask, current, z),
            torch.where(mask, ref, old),
            sum(heated),
        )
    scale = z.new_tensor([temperature if flag else 1.0 for flag in heated])[:, None]
    return z / scale, old / scale, sum(heated)


@torch.no_grad()
def drift(ref, lp, ratio, mass):
    diff = (ref - lp).masked_fill(~torch.isfinite(ref), 0.0)
    kl = (ref.exp() * diff).sum(1)
    outside = (ratio < 0.8) | (ratio > 1.2)
    return (kl * mass).sum().item(), (outside * mass).sum().item()


def ppo(
    model,
    groups,
    alpha,
    *,
    suffix_temperature=1.0,
    all_rewards=None,
    replay=False,
    tail=False,
    fixed_bias=False,
    reward_spread=False,
):
    if reward_spread and not fixed_bias:
        raise ValueError("reward spread requires fixed exploration bias")
    if fixed_bias and not tail:
        raise ValueError("fixed exploration bias requires tail sampling")
    model.zero_grad(set_to_none=True)
    summary = Counter()
    w = np.array([1 - alpha, alpha])
    size = sum(map(len, groups.values()))
    for role in ROLES:
        for t in (False, True):
            b = groups[role, t, False] + groups[role, t, True]
            values = np.stack([r["adv"] for r in b]) @ w
            multi = np.array([r["n_classes"] > 1 for r in b])
            center, scale = values[multi].mean(), max(1.0e-8, values[multi].std())
            normalized = (values - center) / scale
            for r, x, ok in zip(b, normalized, multi, strict=True):
                r["standard"] = float(x) if ok else 0.0
            if not t and all_rewards is not None:
                from v97_sampling import expand

                # Keep the old advantage center and scale to isolate the sampler.
                for r in all_rewards[role]:
                    r["standard"] = (
                        float((r["adv"] @ w - center) / scale)
                        if r["n_classes"] > 1
                        else 0.0
                    )
                b = expand(b, all_rewards[role])
            for batch in chunks(b, 24):
                z, v, old = checked_forward(model, batch, t, summary, replay=replay)
                if suffix_temperature != 1 or tail:
                    z, old, count = behavior_logits(
                        batch,
                        z,
                        old,
                        suffix_temperature,
                        tail=tail,
                        fixed_bias=fixed_bias,
                        reward_spread=reward_spread,
                    )
                    summary["heated_draws"] += count
                lp = z.log_softmax(-1)
                ref = old.log_softmax(-1)
                a = torch.tensor([r["a"] for r in batch])[:, None]
                ratio = (lp.gather(1, a) - ref.gather(1, a)).exp().flatten()
                ad = torch.tensor([r["standard"] for r in batch])
                policy = -torch.minimum(ad * ratio, ad * ratio.clamp(0.8, 1.2))
                target = torch.tensor(
                    np.stack([r["target"] for r in batch]), dtype=v.dtype
                )
                mse = (v - target).square()
                value = mse @ torch.tensor(w, dtype=v.dtype)
                safe = lp.masked_fill(~torch.isfinite(old), 0.0)
                h = (
                    -(lp.exp() * safe).sum(1)
                    / torch.isfinite(old).sum(1).clamp_min(2).log()
                )
                mass = policy.new_tensor([r.get("weight", 1.0) for r in batch])
                if all_rewards is not None:
                    summary["weight"] += mass.sum().item()
                if replay:
                    kl, outside = drift(ref, lp, ratio, mass)
                    summary["old_kl"] += kl / size
                    summary["outside_clip"] += outside / size
                loss = ((policy + 0.5 * value - 0.002 * h) * mass).sum() / size
                loss.backward()
                for k, x in [
                    ("entropy", h),
                    ("policy", policy),
                    ("mse_W", mse[:, 0]),
                    ("mse_J", mse[:, 1]),
                ]:
                    summary[k] += (x.detach() * mass).sum().item() / size
                summary["draws"] += len(batch)
    return dict(summary)


def matched_scale(scores, reference, *, detach_spread=False):
    """Keep the rollout menu's logit spread in the ranking term only.

    The variance floor makes two-way and almost-tied comparisons differentiable.
    By default the live denominator receives gradients. The detached variant
    treats the same multiplier as a constant in the backward pass only.
    """
    valid = torch.isfinite(reference)
    if not torch.equal(valid, torch.isfinite(scores)) or not valid.any():
        raise ValueError("invalid menu support")
    old = reference[valid].detach()
    current = scores[valid]
    scale = ((1 + old.var(unbiased=False)) / (1 + current.var(unbiased=False))).sqrt()
    if detach_spread:
        scale = scale.detach()
    return (scores - current.mean()).masked_fill(~valid, 0) * scale


def rank_penalty(gaps, reference_gaps=None):
    """Per-pair logistic loss. A fixed offset makes gradients depend on margin change."""
    if reference_gaps is not None:
        if (
            reference_gaps.shape != gaps.shape
            or not torch.isfinite(reference_gaps).all()
        ):
            raise ValueError("invalid reference gaps")
        gaps = gaps - reference_gaps.detach()
    return F.softplus(-gaps)


def ranking(
    model,
    menus,
    alpha,
    *,
    select_pairs=pairs,
    replay=False,
    fix_spread=False,
    relative_rank=False,
    pair_masks=None,
    weighted=False,
    focus_top=False,
    center_kinds=False,
    detach_spread=False,
):
    if detach_spread and not center_kinds:
        raise ValueError("detached spread needs contextual ranking")
    if center_kinds and not focus_top:
        raise ValueError("kind centering needs leader comparisons")
    if focus_top and not weighted:
        raise ValueError("leader comparisons require continuous weights")
    if weighted and (relative_rank or pair_masks is not None or not fix_spread):
        raise ValueError(
            "continuous weights require matched spread without masks or offsets"
        )
    if pair_masks is not None and (len(pair_masks) != len(menus) or relative_rank):
        raise ValueError("expected one confirmation mask per original menu")
    if relative_rank and not fix_spread:
        raise ValueError("relative ranking requires matched spread")
    summary = Counter()
    losses = []
    for role in ROLES:
        valid = []
        mass = 0.0
        for index, (who, r, grid) in enumerate(menus):
            if role != who:
                continue
            summary["menus"] += 1
            selected = select_pairs(grid, alpha)
            coefficients = None
            if weighted:
                if focus_top:
                    from v932_focus import reweight

                    selected = reweight(selected, r["logits"])
                coefficients = list(selected.values())
                if any(not math.isfinite(w) or w <= 0 for w in coefficients):
                    raise ValueError("invalid rank weight")
                mass += math.fsum(coefficients)
                selected = list(selected)
            mask = None if pair_masks is None else pair_masks[index]
            if pair_masks is not None:
                if (
                    not isinstance(mask, list)
                    or len(mask) != len(selected)
                    or not all(type(x) is bool for x in mask)
                ):
                    raise ValueError("invalid confirmation mask")
                summary["confirmed_pairs"] += sum(mask)
                summary["confirmed_menus"] += int(any(mask))
            if not selected:
                continue
            valid.append(
                dict(r, preferred=selected, confirmed=mask, coefficients=coefficients)
            )
            summary["ranked"] += 1
            for i, j in selected:
                summary["pairs"] += 1
                summary[f"double_win_{len(grid)}x"] += int(grid[:, [i, j], 0].all())
                summary["double_win_repeats"] += int(grid[:, [i, j], 0].all(1).sum())
        if weighted:
            if not mass > 0:
                raise ValueError("no ranking weight for character")
            summary[role + "_rank_mass"] = mass
        scored = []
        for chunk in chunks(valid):
            z, _, behavior_z = checked_forward(
                model, chunk, False, summary, replay=replay
            )
            scored.extend(zip(chunk, z, behavior_z, strict=True))
        if center_kinds:
            from v933_context import contextual_rows

            scored, count = contextual_rows(scored)
            summary[role + "_centered"] = count
        for r, scores, ref in scored:
            if fix_spread:
                scores = matched_scale(scores, ref, detach_spread=detach_spread)
            i, j = zip(*r["preferred"], strict=True)
            gaps = scores[list(i)] - scores[list(j)]
            anchor = ref[list(i)] - ref[list(j)] if relative_rank else None
            penalty = rank_penalty(gaps, anchor)
            if r["confirmed"] is not None:
                # Veto only. Retain the original pair and menu denominators.
                active = penalty.new_tensor(r["confirmed"])
                penalty = penalty * active
                summary["confirmed_correct"] += int(((gaps > 0) * active).sum())
            if weighted:
                w = penalty.new_tensor(r["coefficients"])
                losses.append((w * penalty).sum() / (2 * mass))
            else:
                losses.append(penalty.mean() / (2 * len(valid)))
            summary["correct_before"] += int((gaps > 0).sum())
            summary["margin_sum"] += gaps.detach().sum().item()
    if not losses:
        return {}, dict(summary)
    loss = torch.stack(losses).sum()
    summary["loss"] = loss.detach().item()
    grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
    return {
        k: g
        for (k, _), g in zip(model.named_parameters(), grads, strict=True)
        if g is not None
    }, dict(summary)


def optimizer_step(model, opt, head_scale, *, block_scale=1.0):
    """Apply independent LR multipliers while preserving Adam slots and ordering."""
    if not math.isfinite(head_scale) or head_scale <= 0:
        raise ValueError("invalid head learning rate multiplier")
    if not math.isfinite(block_scale) or block_scale <= 0:
        raise ValueError("invalid block learning rate multiplier")
    if head_scale == block_scale == 1:
        opt.step()
        return
    first = opt.param_groups[0]
    params = first["params"]
    head = {id(p) for p in model.base.head_ooc.parameters()}
    groups = [(head, head_scale)]
    if block_scale != 1:
        block = {
            id(p) for m in (model.build_last, model.build_norm) for p in m.parameters()
        }
        if block & head:
            raise ValueError("Build block overlaps policy head")
        groups.append((block, block_scale))
    selected = set()
    splits = []
    for ids, scale in groups:
        chosen = [p for p in params if id(p) in ids]
        if not chosen or len(chosen) != len(ids):
            raise ValueError("Build parameters missing from joint optimizer")
        selected.update(ids)
        splits.append(dict(first, params=chosen, lr=first["lr"] * scale))
    first["params"] = [p for p in params if id(p) not in selected]
    original_count = len(opt.param_groups)
    try:
        for group in splits:
            opt.add_param_group(group)
        opt.step()
    finally:
        del opt.param_groups[original_count:]
        first["params"] = params


def merge(
    model,
    opt,
    grad,
    *,
    head_scale=1.0,
    block_scale=1.0,
    diagnostic_rank=False,
    private_rank=False,
):
    if diagnostic_rank and private_rank:
        raise ValueError("conflicting ranking routes")
    common = [
        (p, grad[k])
        for k, p in model.named_parameters()
        if k in grad and p.grad is not None
    ]
    a = math.sqrt(sum(float(p.grad.square().sum()) for p, g in common))
    b = math.sqrt(sum(float(g.square().sum()) for p, g in common))
    dot = sum(float((p.grad * g).sum()) for p, g in common)
    coef = min(0.2, a / (b + 1e-12)) if b else 0.0
    route = {}
    if private_rank:
        # Keep the global control coefficient. Recomputing the cap after
        # routing would also change the update to the private Build tensors.
        private = {
            id(p)
            for module in (model.build_last, model.build_norm, model.base.head_ooc)
            for p in module.parameters()
        }
        retained = [(p, g) for p, g in common if id(p) in private]
        if len(retained) != len(private) or not 0 < len(retained) < len(common):
            raise ValueError("missing shared or private ranking gradient")
        route = {
            "private_rank_norm": math.sqrt(
                sum(float(g.square().sum()) for _, g in retained)
            ),
            "blocked_rank_norm": math.sqrt(
                sum(float(g.square().sum()) for p, g in common if id(p) not in private)
            ),
            "retained_tensors": len(retained),
            "blocked_tensors": len(common) - len(retained),
        }
        common = retained
    # Still measure the unmodified ranking gradient in the no-rank ablation.
    if diagnostic_rank:
        coef = 0.0
    else:
        for p, g in common:
            p.grad.add_(g, alpha=coef)
    norm = nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    optimizer_step(model, opt, head_scale, block_scale=block_scale)
    return {
        "coef": coef,
        "joint_norm": a if common else None,
        "fork_norm": b,
        "cosine": dot / (a * b) if a * b else None,
        "pre_clip": float(norm),
        **route,
    }


@torch.no_grad()
def post_menu(model, menus):
    # Actual post-step divergence at the old policy's natural menu snapshots.
    out = Counter()
    for b in chunks([r for _, r, _ in menus]):
        z = model(pack(b), False)[0]
        old = behavior(b, z)
        delta = (old.log_softmax(1) - z.log_softmax(1)).masked_fill(
            ~torch.isfinite(old), 0.0
        )
        out["kl"] += float((old.softmax(1) * delta).sum()) / len(menus)
        out["tv"] += float((old.softmax(1) - z.softmax(1)).abs().sum()) / (
            2 * len(menus)
        )
        out["changed"] += int((z.argmax(1) != old.argmax(1)).sum())
    return dict(out)


def step(
    tasks,
    source,
    where,
    arms,
    seed,
    budget=BUDGET,
    *,
    select_pairs=pairs,
    build_lam=0.97,
    head_scale=1.0,
    suffix_temperature=1.0,
    dense=False,
):
    started = time.monotonic()
    table = json.loads((ROOT / "calibration.json").read_text())
    base, _ = restore(source)
    if suffix_temperature not in (1.0, 4.0):
        raise ValueError("unrecognized temperature")
    for folder in {p.parent for _, _, p in tasks}:
        cfg = folder / "config.json"
        mode = json.loads(cfg.read_text())[0] if cfg.exists() else None
        warm = mode in ("explore4", "explore4_all")
        if dense != (mode == "explore4_all"):
            raise ValueError("wrong storage mode for dense rewards")
        if warm != (suffix_temperature == 4.0):
            raise ValueError("wrong rollout temperature")
    if not 0 <= build_lam <= 1:
        raise ValueError("bad Build GAE lambda")
    all_rewards = defaultdict(list) if dense else None
    groups, menus, totals = prepare(
        tasks, base, table, seed, budget, build_lam=build_lam, all_rewards=all_rewards
    )
    print("data", totals, flush=True)
    ranks = {
        a: ranking(base, menus, a, select_pairs=select_pairs)
        for a in sorted({ARMS[k][1] for k in arms})
    }
    for alpha in sorted({ARMS[k][0] for k in arms}):
        print("PPO", alpha, flush=True)
        summary = ppo(
            base,
            groups,
            alpha,
            suffix_temperature=suffix_temperature,
            all_rewards=all_rewards,
        )
        for key in arms:
            beta, rank = ARMS[key]
            if alpha != beta:
                continue
            m, opt = restore(source)
            for p, g in zip(m.parameters(), base.parameters(), strict=True):
                p.grad = None if g.grad is None else g.grad.clone()
            grad, info = ranks[rank]
            report = {
                "arm": key,
                "alpha": alpha,
                "build_lam": build_lam,
                "suffix_temperature": suffix_temperature,
                "rank_alpha": rank,
                "training": totals,
                "ppo": summary,
                "ranking": info,
                "gradient": merge(m, opt, grad, head_scale=head_scale),
                "build_head_lr_multiplier": head_scale,
                "menu_after": post_menu(m, menus),
                "calibration": digest(ROOT / "calibration.json"),
                "source": [digest(f) for f in weights(source)],
                "elapsed": time.monotonic() - started,
            }
            if dense:
                report["all_suffix_rewards"] = True
            path = where / key
            if select_pairs is not pairs:
                report["pair_selector"] = select_pairs.__name__
            path.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model": m.state_dict(), "optimizer": opt.state_dict()},
                path / "joint.pt",
            )
            for t, file in enumerate(weights(path)):
                m.export(file, bool(t), "v9-3-" + key.lower())
            report["actors"] = [digest(f) for f in weights(path)]
            tmp = path / "summary.tmp"
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
            tmp.replace(path / "summary.json")
            print(
                "completed",
                key,
                info,
                report["menu_after"],
                report["elapsed"],
                flush=True,
            )
