"""Paired terminal PPO. Change only combat coverage vs. the sampled fit."""

import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import loom_fit
from loom_fit import LIMIT, RATE, STEPS, objective
from loom_trial import ROOT as PRIOR
from soft_fit import actor_files
from span_data import ROOT, batches
from switch_fit import restore
from v9_collect import digest

LABELS = ("binary", "span")


def config():
    c = loom_fit.config()
    for k in ("loom_full", "span_data", "span_fit"):
        c["sources"][k] = digest(Path(k + ".py"))
    c["sampled"] = [loom_fit.validate(k)["checkpoint"] for k in loom_fit.LABELS]
    return c


def validate(label):
    folder = ROOT / label
    d = json.loads((folder / "summary.json").read_text())
    data = d["training"]
    coverage = data["full_combat"]
    if (
        label not in LABELS
        or label != d["label"]
        or d["config"] != config()
        or d["actors"] != list(map(digest, actor_files(folder)))
        or d["checkpoint"] != digest(folder / "joint.pt")
        or coverage["original"] + coverage["restored"] != coverage["total"]
        or sum(sum(v) for v in coverage["by_source"].values()) != coverage["total"]
        or not all(0 <= v <= 0.003 for v in data["errors"])
        or len(d["path"]) != STEPS + 1
        or not all(-1e-6 <= d["final"][k][1] <= limit for k, limit in LIMIT.items())
        or not all(v > 0 for v in d["movement"].values())
        or d["sampled_difference"]["build"] > 1e-5
        or not d["sampled_difference"]["combat"] > 0
    ):
        raise ValueError("invalid full-coverage model")
    return d


def difference(model, col):
    import torch

    before = torch.load(
        PRIOR / loom_fit.LABELS[col] / "joint.pt", map_location="cpu", weights_only=True
    )["model"]
    now = model.state_dict()
    if before.keys() != now.keys():
        raise ValueError("changed parameter layout")
    errors = {"build": 0.0, "combat": 0.0}
    for name, tensor in now.items():
        k = (
            "combat"
            if name.startswith(("base.blocks.3.", "base.norm.", "base.head_combat."))
            else "build"
        )
        errors[k] = max(
            errors[k], (tensor.double() - before[name].double()).abs().max().item()
        )
    return errors


def fit(label, stream, info):
    import torch

    from loom_net import groups

    col = LABELS.index(label)
    model, _ = restore()
    model.eval()
    params = groups(model)
    origin = {
        n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad
    }
    optimizer = torch.optim.Adam(
        [{"params": ps, "lr": RATE[k]} for k, ps in params.items()]
    )
    history = []
    for i in range(STEPS + 1):
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        result = objective(model, stream, col, i < STEPS)
        print(label, i, round(time.monotonic() - started, 1), result, flush=True)
        history.append(result)
        if not all(-1e-6 <= result[k][1] <= v for k, v in LIMIT.items()):
            raise ValueError(
                "KL boundary exceeded, cannot isolate sampling with this update"
            )
        if i < STEPS:
            optimizer.step()
    movement = {
        k: float((p.detach() - origin[k]).norm())
        for k, p in model.named_parameters()
        if k in origin
    }
    comparison = difference(model, col)
    print("peak weight difference from sampled run", comparison, flush=True)
    if comparison["build"] > 1e-5 or not comparison["combat"] > 0:
        raise ValueError("different build update or same combat tower")
    folder = ROOT / label
    folder.mkdir(exist_ok=True)
    if (folder / "summary.json").exists():
        raise ValueError("occupied destination")
    b, c, d = actor_files(folder)
    model.export(b, False, label)
    model.export(c, True, label)
    model.export(d, False, label, draft=True)
    torch.save({"model": model.state_dict()}, folder / "joint.pt")
    report = {
        "label": label,
        "config": config(),
        "training": info,
        "params": {k: sum(p.numel() for p in ps) for k, ps in params.items()},
        "movement": movement,
        "sampled_difference": comparison,
        "path": history,
        "final": history[-1],
        "actors": list(map(digest, (b, c, d))),
        "checkpoint": digest(folder / "joint.pt"),
    }
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(folder / "summary.json")
    validate(label)
    print("saved", label, flush=True)


def train():
    import torch

    from loom_batches import check

    torch.set_num_threads(3)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as scratch:
        stream, info = batches(Path(scratch))
        print("packing complete", info, flush=True)
        info["errors"] = check(restore()[0].eval(), stream)
        print("verified", info["errors"], flush=True)
        for label in reversed(LABELS):
            if (ROOT / label / "summary.json").exists():
                if validate(label)["training"] != info:
                    raise ValueError("different samples in this arm")
            else:
                fit(label, stream, info)


if __name__ == "__main__":
    train()
