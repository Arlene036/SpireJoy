"""Terminal sibling-relative PPO over all Act 2 boss decisions, including combat choices."""

import json
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
import torch

from g26_eval import HEROES, encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g117_objective import clipped, decode_trial, tensors
from g120_train import PARENT, SCOPES
from g122_collect import REPS, ROOT, gather
from g122_gain import spread
from g122_play import ARMS, CAL, folder
from v8_collect import digest

OUT = Path("results/graph122-training.json")
STEPS = 2
LR = 0.00010
GAIN_STEPS = 120
TEMP = 0.30
BATCH = 96


def origin():
    return {
        str(p): digest(p)
        for p in (
            Path("g122_train.py"),
            Path("g122_gain.py"),
            Path("g117_objective.py"),
            Path("g122_play.py"),
            Path("GRAPH122_PLAN.md"),
            Path("results/graph120-training.json"),
            ROOT / "complete.json",
            PARENT / "scratch.pt",
            folder(ARMS["build_only"]) / "scratch.pt",
        )
    }


def rewards(trials):
    if len(trials) != REPS or any(t["cap"] for t in trials):
        raise ValueError("incomplete group")
    r = np.array(
        [0.5 * t["terminal"] + 0.25 * t["clear"] * (1 + t["joy"]) for t in trials]
    )
    if not np.isfinite(r).all() or r.min() < 0 or r.max() > 1:
        raise ValueError("invalid reward")
    return (r - r.mean()) * len(r) / (len(r) - 1)


def sequences():
    groups = {h: [] for h in HEROES}
    stats = {
        h: {"roots": 0, "clear": 0, "won": 0, "mixed": 0, "rows": 0, "choices2": 0}
        for h in HEROES
    }
    for t, trials in gather():
        h = t["hero"]
        a = rewards(trials)
        n = sum(x["clear"] for x in trials)
        v = stats[h]
        v["roots"] += 1
        v["clear"] += n
        v["won"] += sum(x["won"] for x in trials)
        v["mixed"] += int(0 < n < len(trials))
        for x, adv in zip(trials, a, strict=True):
            scores = dict(x["offsets"])
            for r, d in decode_trial(x):
                v["rows"] += 1
                v["choices2"] += int(r["dtype"] == 2)
                groups[h].append((r, d, float(adv), spread(scores[r["index"]])))
    return groups, stats


def pack(group):
    b, e, z, m, d, a, v = tensors([r[:3] for r in group])
    u = torch.tensor([r[3] for r in group])[:, None]
    return b, e, z, m, d, a, v, u


def batches(g, epoch):
    order = [item for pool in g.values() for item in pool]
    Random(12290000 + epoch).shuffle(order)
    for i in range(0, len(order), BATCH):
        yield order[i : i + BATCH]


def kl(new, old, m):
    def log(x):
        return x.masked_fill(~m, -1e7).log_softmax(1)

    p, q = log(old), log(new)
    return (p.exp() * (p - q)).sum(1).mean()


def objective(new, z, m, a, v):
    loss, clip = clipped(new, z, m, a, v)
    penalty = kl(new, z, m)
    return loss + 0.05 * penalty, (loss.item(), clip.item(), penalty.item())


@torch.no_grad()
def prepare(g, net):
    err = 0
    data = []
    for group in batches(g, 0):
        b, e, z, m, d, a, v, u = pack(group)
        gap = float((((net(b, e) + d) / TEMP - z)[m]).abs().max())
        if not 0 <= gap < 5e-4:
            raise ValueError(("sampling mismatch", gap))
        err = max(err, gap)
        data.append((z, m, d, a, v, u))
    width = max(len(t[0][0]) for t in data)

    def stack(i):
        return torch.cat(
            [
                torch.nn.functional.pad(x[i], (0, width - x[i].shape[1]))
                if i < 3
                else x[i]
                for x in data
            ]
        )

    return tuple(stack(i) for i in range(6)), err


def fit_gain(cache, conditional):
    z, m, d, a, v, u = cache
    param = torch.nn.Parameter(torch.ones(2 if conditional else 1))
    opt = torch.optim.Adam([param], lr=0.01)
    for _ in range(GAIN_STEPS):
        opt.zero_grad(set_to_none=True)
        gain = param[0] + u * (param[-1] - param[0])
        new = z + (gain - 1) * d / TEMP
        loss, stats = objective(new, z, m, a, v)
        loss.backward()
        opt.step()
        with torch.no_grad():
            param.clamp_(0.15, 1.85)
    return [round(x.item() * 1e6) for x in (param[0], param[-1])], stats


def train():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    before = origin()
    g, info = sequences()
    print(info, flush=True)
    net = read_net(PARENT)
    x, err = prepare(g, net)
    print("verified", err, flush=True)
    cal = {}
    for k in ("conditional", "uniform"):
        cal[k], cal[k + "_loss"] = fit_gain(x, k == "conditional")
    CAL.write_text(encode(cal) + "\n")
    print("gain", cal, flush=True)
    params = [p for k, p in net.named_parameters() if k.startswith(SCOPES[1])]
    opt = torch.optim.Adam(params, lr=LR, eps=1e-6)
    log = []
    for epoch in range(STEPS):
        results = []
        for group in batches(g, epoch):
            b, e, z, m, d, a, v, _ = pack(group)
            new = (net(b, e) + d) / TEMP
            loss, stats = objective(new, z, m, a, v)
            opt.zero_grad(set_to_none=True)
            loss.backward(inputs=params)
            torch.nn.utils.clip_grad_norm_(params, 0.5, error_if_nonfinite=True)
            opt.step()
            results.append(stats)
        row = [fmean(v) for v in zip(*results, strict=True)]
        print(epoch, len(results), row, flush=True)
        log.append(
            {"steps": len(results), "loss": row[0], "clip": row[1], "kl": row[2]}
        )
    checkpoint(net, folder(ARMS["sequence"]))
    build = read_net(folder(ARMS["build_only"])).state_dict()
    with torch.no_grad():
        for k, p in net.named_parameters():
            if k.startswith(SCOPES[10]):
                p.copy_(build[k])
    checkpoint(net, folder(ARMS["joint"]))
    if before != origin():
        raise ValueError("source changed")
    d = {
        "source": before,
        "calibration": cal,
        "epochs": log,
        "max_error": err,
        "heroes": info,
        "rows": len(x[0]),
        "spread": float(x[-1].mean()),
        "artifacts": verify(),
    }
    OUT.write_text(encode(d) + "\n")


def verify():
    control = json.loads(Path("results/graph120-training.json").read_text())
    if (
        digest(folder(ARMS["build_only"]) / "scratch.pt")
        != control["actors"]["build_only"]["tensor"]
    ):
        raise ValueError("unverified draft")
    models = {
        k: read_net(folder(ARMS[k])).state_dict()
        for k in ("sequence", "joint", "build_only", "parent")
    }
    changes = {}
    for k, p in models["parent"].items():
        b, c, both = (models[m][k] for m in ("build_only", "sequence", "joint"))
        if not torch.equal(p, b) and not k.startswith(SCOPES[10]):
            raise ValueError("build drift")
        if not torch.equal(p, c) and not k.startswith(SCOPES[1]):
            raise ValueError("combat drift")
        if not torch.equal(both, b if k.startswith(SCOPES[10]) else c):
            raise ValueError("wrong composition")
    for k, m in models.items():
        changes[k] = {
            "weights": identity(folder(ARMS[k])),
            "n": sum(not torch.equal(p, m[n]) for n, p in models["parent"].items()),
        }
    if not changes["sequence"]["n"] or not changes["build_only"]["n"]:
        raise ValueError("no learned change")
    return changes


if __name__ == "__main__":
    train()
