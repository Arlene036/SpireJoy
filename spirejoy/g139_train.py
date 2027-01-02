"""Conditional label centering. The starting weights and all fork menus are from scratch."""

import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import g138_model as model
import g138_train as prior
import g139_play as play
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_train import PRIVATE, optimize
from g134_target import CAP, target
from g134_train import compare
from g136_train import scales
from v8_collect import digest

OUT = Path("results/graph139-training.json")
START = prior.START
BATCH = prior.BATCH


def origin():
    files = prior.origin()["files"]
    files.update(
        {
            str(p): digest(Path(p))
            for p in (
                "g139_train.py",
                "g139_play.py",
                "g139_runner.py",
                "GRAPH139_PLAN.md",
                prior.OUT,
            )
        }
    )
    return {"actor": play.stamp("guard"), "files": files}


def rotations(q, p, cards, scale):
    """Project the conditional card target. The nuisance term averages the cyclic orbit."""
    ids = np.flatnonzero(cards)
    if (
        q.shape != (4, len(p))
        or p.shape != cards.shape
        or cards.dtype != bool
        or len(ids) < 2
    ):
        raise ValueError("require four streams and at least two cards")
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    labels = []
    for r in range(len(ids)):
        v = q.copy()
        v[:, ids] = q[:, np.roll(ids, r)]
        labels.append(target(v, p, scale))
    y = np.stack(labels)
    out = y.copy()
    mass = y[:, ids].sum(1, keepdims=True)
    if p[ids].sum() == 0 or (mass == 0).any():
        return y, out, 0.0
    base = p[ids] / p[ids].sum()
    raw = y[:, ids] / mass
    delta = raw - raw.mean(0)
    bound = -delta.min(0)
    ok = bound > 0
    factor = min(
        1.0,
        float(np.min(base[ok] / bound[ok], initial=1.0)),
        CAP / max(0.5 * np.abs(delta).sum(1).max(), 1e-12),
    )
    cond = np.maximum(base + factor * delta, 0.0)
    out[:, ids] = mass * cond
    if (
        not np.allclose(cond.mean(0), base, rtol=0, atol=1e-10)
        or not np.allclose(out.sum(1), 1.0)
        or (out < 0).any()
    ):
        raise ValueError("invalid treatment")
    return y, out, factor


def label(data, scale):
    counts = Counter()
    for t in data:
        tau = scale[t["role"]]
        x = t["full"]
        cards = t["case"][2].eq(17).numpy()
        if t["role"] == "draft" and cards.sum() > 1:
            old, new, factor = rotations(x, t["p"], cards, tau)
            y, z = old[0], new[0]
            counts["drafts"] += 1
            counts["shrink_sum"] += factor
            counts["changed"] += int(abs(y - z).sum() > 2e-6)
            counts["total_variation_sum"] += float(0.5 * abs(y - z).sum())
        else:
            y = z = target(x, t["p"], tau)
        t["targets"] = {
            "single": torch.tensor(y, dtype=torch.float32),
            "full": torch.tensor(z, dtype=torch.float32),
        }
    return counts


def fit(ref, data, trial=False):
    schedule = prior.plan(data)
    nets = {k: deepcopy(ref) for k in ("local", "joint")}
    opts = {k: optimize(net) for k, net in nets.items()}
    links = {}
    for k, opt in opts.items():
        param = torch.nn.Parameter(torch.zeros(10, 32), requires_grad=True)
        links[k] = param
        if param.requires_grad:
            opt.add_param_group({"params": [param], "lr": 0.01})
    history = []
    exposure = Counter()
    for step, ordered in enumerate(schedule):
        if trial and step >= 4:
            break
        if step % 16 == 0:
            stats = {k: Counter() for k in nets}
        for role, ids in ordered.items():
            for j in ids:
                x = data[j]
                exposure[f"{role}/{x['tag']}/{x['hero']}"] += 1
        for k, m in nets.items():
            batch = ordered
            opt = opts[k]
            opt.zero_grad(set_to_none=True)
            for role in ("draft", "combat"):
                prior.objective(
                    m, links[k], [data[j] for j in batch[role]], k, stats[k]
                )
            for group in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(
                    group["params"], 0.5, error_if_nonfinite=True
                )
            opt.step()
        if (step + 1) % 16 == 0:
            history.append(
                {k: {u: r / 16 for u, r in v.items()} for k, v in stats.items()}
            )
            print(step + 1, history[-1]["joint"], flush=True)
    for a, b in [("joint", "local")]:
        if not all(
            torch.equal(t, nets[b].state_dict()[n])
            for n, t in nets[a].state_dict().items()
            if n.startswith(PRIVATE["combat"])
        ):
            raise ValueError("graph affected combat optimization")
        if not links[a].count_nonzero() or not links[b].count_nonzero():
            raise ValueError("missing treatment")
    return nets, links, history, exposure


def run(mode):
    if mode not in ("fit", "reproduce", "smoke"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = origin() if mode != "smoke" else {}
    ref = read_net(START).requires_grad_(False)
    data, errors = prior.load("train", ref, mode == "smoke")
    scale = scales(data)
    if any(t["opening"] in play.TEST for t in data):
        raise ValueError("overlap")
    intervention = label(data, scale)
    nets, links, history, exposure = fit(ref, data, mode == "smoke")
    results = {}
    for k, net in nets.items():
        delta = compare(ref, net)
        if mode == "smoke":
            print(k, delta, errors)
            continue
        folder = play.folder(play.ARMS[k])
        probes = play.PROBES if k == "joint" else {}
        if mode == "fit" and not folder.exists():
            checkpoint(net, folder)
            model.write(folder, links[k], probes)
        saved, w = model.read(folder)
        if not torch.equal(w, links[k]) or any(
            not torch.equal(model.read(folder, n)[1], w * r) for n, r in probes.items()
        ):
            raise ValueError("changed projection")
        if not all(
            torch.equal(t, saved.state_dict()[n]) for n, t in net.state_dict().items()
        ):
            raise ValueError("different policy")
        if k == "local":
            ctrl, u = model.read(prior.play.folder(prior.play.ARMS["joint"]))
            if not torch.equal(w, u) or any(
                not torch.equal(t, ctrl.state_dict()[n])
                for n, t in net.state_dict().items()
            ):
                raise ValueError("original fit not reproduced")
        results[k] = {
            "changed": delta,
            "input_norm": float(w.norm()),
            "probes": {key: digest(folder / (key + ".json")) for key in probes},
            "weights": identity(folder),
            "tensor": digest(folder / "scratch.pt"),
        }
    if mode == "smoke":
        return
    if src != origin():
        raise ValueError("source drift")
    doc = {
        "inputs": src,
        "intervention": intervention,
        "scale": scale,
        "errors": errors,
        "steps": len(history) * 16,
        "batch": BATCH,
        "history": history,
        "exposure": exposure,
        "artifacts": results,
    }
    if mode == "reproduce" or OUT.exists():
        if json.loads(OUT.read_text()) != doc:
            raise ValueError("changed training record")
        print("reproduced both fits and training record")
    else:
        OUT.write_text(encode(doc) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
