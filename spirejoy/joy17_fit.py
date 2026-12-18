"""Matched Win and terminal Joy PPO fits with explicit legal-action entropy."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joy16_fit as parent
from chord_fit import valid_step
from chord_loss import adjust, fork_loss
from joy17_cross import ROOT
from junction_data import write
from loom_fit import MASS, PENALTY, RATE, ROUTES, STEPS
from soft_fit import actor_files
from v9_collect import digest

LABELS = ("win17", "joy17")
ENTROPY = 0.02


def config():
    return {
        "parent": parent.config(),
        "entropy": ENTROPY,
        "source": digest(Path(__file__)),
    }


def terms(z, b, col):
    import torch

    from loom_net import clipped

    logp = z.log_softmax(1)
    old = b["old"]
    kl = (old.exp() * (old - logp)).sum(1)
    policy = clipped(logp, old, b["action"], b["adv"][:, col])
    entropy = -(logp.exp() * logp).sum(1)
    return torch.stack([policy, kl, entropy], dim=-1).T @ b["weight"]


def objective(model, rows, col, train):
    import torch

    from loom_net import forward

    agg = torch.zeros(3, 3, dtype=torch.float64)
    with torch.set_grad_enabled(train):
        for b in rows:
            if "pair" in b:
                raise ValueError("comparisons must be separate from PPO")
            k = b["route"]
            z, _ = forward(model, b)
            res = terms(z, b, col)
            if train:
                loss = MASS[k] * (PENALTY[k] * res[1] - res[0] - ENTROPY * res[2])
                loss.backward()
            agg[k] += res.detach().double()
    if not torch.isfinite(agg).all():
        raise ValueError("nonfinite update")
    return dict(zip(ROUTES, agg.tolist(), strict=True), ranking=0.0)


def update(actor, rows, pair, col):
    import torch

    from loom_net import groups

    params = groups(actor)
    initial = {k: [w.detach().clone() for w in v] for k, v in params.items()}
    opt = torch.optim.Adam([{"params": v, "lr": RATE[k]} for k, v in params.items()])
    history = []
    for step in range(STEPS + 2):
        train = step < STEPS
        if step == STEPS + 1:
            solution = adjust(actor, rows, pair, col)
        opt.zero_grad(set_to_none=True)
        record = objective(actor, rows, col, train)
        record["comparison"] = fork_loss(actor, pair, col, train)
        print(LABELS[col], step, record, flush=True)
        if not valid_step(record):
            raise ValueError("out of trust region")
        history.append(record)
        if train:
            opt.step()
    delta = {
        k: max(
            (w - x).detach().abs().max().item()
            for w, x in zip(v, initial[k], strict=True)
        )
        for k, v in params.items()
    }
    return {"path": history, "delta": delta, "solve": solution}


def verify(label):
    out = ROOT / label
    d = json.loads((out / "summary.json").read_text())
    files = actor_files(out)
    if not (
        d["label"] == label
        and d["column"] == LABELS.index(label)
        and d["config"] == config()
        and d["checkpoint"] == digest(out / "joint.pt")
        and d["actors"] == list(map(digest, files))
        and len(d["path"]) == STEPS + 2
        and all(
            valid_step(s)
            and 0 < s["comparison"] < 100
            and all(s[k][2] > 0 for k in ROUTES)
            for s in d["path"]
        )
        and all(x > 0 for x in d["delta"].values())
        and 0 < d["solve"]["fraction"] <= 1
        and abs(d["solve"]["after"]["slope"] - 1) < 1e-5
        and abs(d["solve"]["after"]["kl"] - d["path"][-1]["draft"][1]) < 1e-5
    ):
        raise ValueError("unverified policy")
    return files


def train():
    import torch

    torch.set_num_threads(3)
    ROOT.mkdir(parents=True, exist_ok=True)
    stamp = config()
    with TemporaryDirectory(dir=ROOT) as folder:
        data = None
        for col, label in enumerate(LABELS):
            out = ROOT / label
            if not (out / "summary.json").exists():
                if data is None:
                    data = parent.prepare(Path(folder))
                start, rows, pair, signal = data
                actor = copy.deepcopy(start)
                summary = update(actor, rows, pair, col)
                if config() != stamp:
                    raise ValueError("changed inputs")
                out.mkdir(exist_ok=True)
                paths = actor_files(out)
                for i, path in enumerate(paths):
                    actor.export(path, i == 1, label, draft=i == 2)
                torch.save({"model": actor.state_dict()}, out / "joint.pt")
                summary.update(
                    label=label,
                    column=col,
                    signal=signal,
                    config=stamp,
                    actors=list(map(digest, paths)),
                    checkpoint=digest(out / "joint.pt"),
                )
                write(out / "summary.json", summary)
            print("verified", verify(label), flush=True)


if __name__ == "__main__":
    train()
