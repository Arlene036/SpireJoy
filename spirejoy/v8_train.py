"""One on-policy V8-B iteration, balanced by character and tower."""

import json
import time
from collections import Counter
from itertools import chain

import numpy as np
import torch
from torch import nn

from v8_collect import ROLES, ROOT, manifest, read
from v8_model import Joint, array, pack

SEED = 81937
STRATA = [(role, combat) for role in ROLES for combat in (False, True)]


def chunks(rows, size=24):
    ordered = sorted(rows, key=lambda x: x["n_tok"])
    for i in range(0, len(rows), size):
        yield ordered[i : i + size]


def games(label):
    for ps, end in chain(read(label), read(label + "2")):
        if not ps or any(p["cb"] != i for i, p in enumerate(ps)):
            raise ValueError("Incomplete episode")
        yield ps, end["char"], float(end["outcome"] == "won")


def warmup(model):
    # Fixed time quantiles per game and route for critic calibration only.
    # Policy updates below retain every decision from a fresh, separate panel.
    selected = [[], []]
    outcomes = Counter()
    for ps, role, w in games("warm"):
        outcomes[role] += int(w)
        for combat in (0, 1):
            rows = [p for p in ps if p["is_combat"] == bool(combat)]
            if rows:
                for i in np.linspace(0, len(rows) - 1, min(len(rows), 24), dtype=int):
                    selected[combat].append(dict(array(rows[i]), w=w))
    report = {"wins": dict(outcomes)}
    for k, rows in enumerate(selected):
        batches = list(chunks(rows))
        with torch.no_grad():
            x = torch.cat([model(pack(b), bool(k))[2] for b in batches])
        y = torch.tensor([r["w"] for b in batches for r in b])
        if y.min() == y.max():
            raise ValueError("Only one outcome for value warm-up")
        head = model.values[k]
        opt = torch.optim.Adam(head.parameters(), lr=0.003)
        for _ in range(15):
            opt.zero_grad()
            loss = (head(x).flatten() - y).square().mean()
            loss.backward()
            opt.step()
        report[("build", "combat")[k]] = {"points": len(y), "mse": loss.item()}
    return report


def episode_table(episodes):
    rows = []
    cols = {
        k: []
        for k in ("run_uid", "t", "is_combat", "reward", "done", "bootstrap", "actor")
    }
    wins = Counter()
    for uid, (ps, role, w) in enumerate(episodes):
        wins[role] += int(w)
        for t, p in enumerate(ps):
            done = t == len(ps) - 1
            for k, v in zip(
                cols,
                (uid, t, p["is_combat"], w if done else 0.0, done, False, 0),
                strict=True,
            ):
                cols[k].append(v)
            rows.append(dict(array(p), role=role, index=len(rows)))
    return rows, cols, dict(wins)


def behavior(batch, z):
    old = torch.full_like(z, -torch.inf)
    for i, row in enumerate(batch):
        old[i, : row["n_classes"]] = torch.tensor(row["logits"])
    if not torch.equal(torch.isfinite(z), torch.isfinite(old)):
        raise ValueError("Legal actions changed")
    return old


@torch.no_grad()
def prepare(model, rows, table, *, tie_tolerance=0.0):
    from ppo.e2e import algo

    old_v = np.full(len(rows), np.nan)
    groups = {}
    audits = {}
    for role, combat in STRATA:
        group = [r for r in rows if (r["role"], r["is_combat"]) == (role, combat)]
        groups[role, combat] = group
        err = 0.0
        changed = 0
        tie_gap = 0.0
        for chunk in chunks(group):
            z, v, _ = model(pack(chunk), combat)
            old = behavior(chunk, z)
            legal = torch.isfinite(old)
            err = max(err, (old[legal] - z[legal]).abs().max().item())
            x, y = old.argmax(1, keepdim=True), z.argmax(1, keepdim=True)
            changed += (x != y).sum().item()
            tie_gap = max(
                tie_gap,
                (old.gather(1, x) - old.gather(1, y)).max().item(),
                (z.gather(1, y) - z.gather(1, x)).max().item(),
            )
            old_v[[r["index"] for r in chunk]] = v.numpy()
        key = role + ("/combat" if combat else "/build")
        audits[key] = {
            "max_logit_error": err,
            "argmax_mismatch": changed,
            "max_argmax_gap": tie_gap,
            "rows": len(group),
            "actions": sum(r["n_classes"] > 1 for r in group),
            "by_type": dict(Counter(r["dtype"] for r in group)),
        }
        print("replay", key, audits[key], flush=True)
        if (
            not np.isfinite(err)
            or err > 0.003
            or (changed and (not tie_tolerance or tie_gap > tie_tolerance))
        ):
            raise ValueError("Initial actor did not replay deterministically")
    ret = algo.compute_returns(table, old_v, lam_r=0.97, lam_c=0.95)
    if not ret.pi.all() or not ret.trained.all():
        raise ValueError("Lost rollout rows")
    for group in groups.values():
        raw = ret.adv[[r["index"] for r in group if r["n_classes"] > 1]]
        if len(raw) < 2 or raw.std() < 1e-7:
            raise ValueError("Insufficient advantage variation")
        mu, sd = raw.mean(), raw.std()
        for r in group:
            i = r["index"]
            r.update(
                adv=(ret.adv[i] - mu) / sd if r["n_classes"] > 1 else 0.0,
                target=ret.target[i],
            )
    return groups, audits


def objectives(z, old, v, a, adv, target):
    # Ignore padded logits in entropy and exact KL, without evaluating 0*(-inf).
    valid = torch.isfinite(old)
    logp = z.log_softmax(-1).masked_fill(~valid, 0)
    logq = old.log_softmax(-1).masked_fill(~valid, 0)
    ratio = (logp - logq).gather(1, a[:, None]).flatten().exp()
    policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    entropy = -(z.softmax(-1) * logp).sum(1) / valid.sum(1).clamp_min(2).float().log()
    kl = (old.softmax(-1) * (logq - logp)).sum(1)
    policy = torch.where(valid.sum(1) > 1, policy, 0.0)
    return torch.stack([policy, (v - target).square(), entropy, kl], 1)


def loss(model, batch, combat):
    z, v, _ = model(pack(batch), combat)
    old = behavior(batch, z)
    a = torch.tensor([r["a"] for r in batch])
    adv = torch.tensor([r["adv"] for r in batch], dtype=torch.float32)
    target = torch.tensor([r["target"] for r in batch], dtype=torch.float32)
    return objectives(z, old, v, a, adv, target)


def accumulate(model, groups, opt, epoch):
    # Accumulate one exact full-panel gradient. No tower gets a stale shared trunk.
    opt.zero_grad(set_to_none=True)
    sums = torch.zeros(4)
    for role, combat in STRATA:
        group = groups[role, combat]
        for batch in chunks(group):
            terms = loss(model, batch, combat).sum(0) / (len(STRATA) * len(group))
            (terms[0] + 0.5 * terms[1] - 0.002 * terms[2]).backward()
            sums += terms.detach()
        print(
            "backward",
            epoch,
            role,
            "combat" if combat else "build",
            len(group),
            flush=True,
        )
    return sums


def finish_step(model, opt, sums):
    parts = {
        "shared": model.base.blocks[0],
        "build": model.build_last,
        "combat": model.base.blocks[3],
        "build_policy": model.base.head_ooc,
        "combat_policy": model.base.head_combat,
    }
    norms = {
        k: float(torch.stack([p.grad.norm() for p in part.parameters()]).norm())
        for k, part in parts.items()
    }
    if not all(n > 0 for n in norms.values()):
        raise ValueError("Inactive tower")
    total = nn.utils.clip_grad_norm_(
        model.parameters(), 0.5, error_if_nonfinite=True
    ).item()
    opt.step()
    return {
        "gradient_norm": norms,
        "total_before_clip": total,
        "policy": sums[0].item(),
        "mse": sums[1].item(),
        "entropy": sums[2].item(),
        "kl_before_step": sums[3].item(),
    }


def update(model, groups, opt, epoch):
    return finish_step(model, opt, accumulate(model, groups, opt, epoch))


@torch.no_grad()
def audit(model, groups):
    out = {}
    for (role, combat), group in groups.items():
        kl = 0.0
        flips = 0
        for batch in chunks(group):
            z, _, _ = model(pack(batch), combat)
            old = behavior(batch, z)
            flips += int((old.argmax(1) != z.argmax(1)).sum())
            lp = (old.log_softmax(1) - z.log_softmax(1)).masked_fill(
                ~torch.isfinite(old), 0.0
            )
            kl += (old.softmax(1) * lp).sum().item()
        out[role + ("/combat" if combat else "/build")] = {
            "mean_kl": kl / len(group),
            "top1_changes": flips,
        }
    return out


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(5)
    start = time.monotonic()
    model = Joint()
    report = {
        "seed": SEED,
        "parameters": sum(p.numel() for p in model.parameters()),
        "data": {k: manifest(k) for k in ("warm", "warm2", "train", "train2")},
    }
    report["warm"] = warmup(model)
    print("critic warmup", report["warm"], flush=True)
    rows, table, report["train_wins"] = episode_table(games("train"))
    print("train", len(rows), report["train_wins"], flush=True)
    groups, report["replay"] = prepare(model, rows, table)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5, eps=1e-5)
    report["epochs"] = []
    for epoch in (1, 2):
        item = update(model, groups, opt, epoch)
        report["epochs"].append(item)
        print(
            "update",
            epoch,
            item,
            "elapsed",
            round(time.monotonic() - start),
            flush=True,
        )
    report["after"] = audit(model, groups)
    for combat, name in ((False, "build"), (True, "combat")):
        model.export(ROOT / (name + ".e2ew"), combat)
    report["seconds"] = round(time.monotonic() - start, 2)
    torch.save(
        {"model": model.state_dict(), "optimizer": opt.state_dict(), "report": report},
        ROOT / "joint.pt",
    )
    (ROOT / "training.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("saved", report["after"], report["seconds"], flush=True)


if __name__ == "__main__":
    main()
