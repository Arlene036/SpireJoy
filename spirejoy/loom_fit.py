"""Joint Transformer update on full public states. No live decisions at scoring."""

import json
from pathlib import Path

from loom_data import prepare
from loom_trial import ROOT
from prism_cache import ROUTES
from prism_fit import config as parent_config
from prism_forks import BINARY
from soft_fit import actor_files
from switch_fit import restore
from v9_collect import digest

LABELS = ("binary", "loom")
RATE = {"draft": 0.003, "build": 0.00016, "combat": 0.00005}
LIMIT = {"draft": 0.045, "build": 0.005, "combat": 0.0015}
PENALTY = (0.025, 0.10, 0.2)
MASS = (0.55, 0.20, 0.25)
RANK = 0.04
STEPS = 3


def config():
    c = parent_config()
    c["fork"] = digest(BINARY)
    for name in (
        "prism_forks",
        "loom_reward",
        "loom_cache",
        "loom_data",
        "loom_net",
        "loom_batches",
        "loom_fit",
    ):
        c["sources"][name] = digest(Path(name + ".py"))
    return c


def validate(label):
    folder = ROOT / label
    d = json.loads((folder / "summary.json").read_text())
    if (
        label not in LABELS
        or label != d["label"]
        or d["config"] != config()
        or d["actors"] != list(map(digest, actor_files(folder)))
        or digest(folder / "joint.pt") != d["checkpoint"]
        or not all(0 <= e <= 0.003 for e in d["training"]["errors"])
        or not all(-1e-6 <= d["final"][k][1] <= LIMIT[k] for k in ROUTES)
        or not all(v > 0 for v in d["movement"].values())
    ):
        raise ValueError("invalid policy")
    return d


def objective(model, batches, col, train):
    import torch

    from loom_net import terms

    agg = torch.zeros(3, 2, dtype=torch.float64)
    rank = 0.0
    with torch.set_grad_enabled(train):
        for b in batches:
            k = b["route"]
            res, pair = terms(model, b, col)
            if train:
                loss = MASS[k] * (PENALTY[k] * res[1] - res[0]) + RANK * pair
                loss.backward()
            agg[k] += res.detach().double()
            rank += pair.item()
    if not torch.isfinite(agg).all():
        raise ValueError("nonfinite update")
    return dict(zip(ROUTES, agg.tolist(), strict=True), ranking=rank)


def save(label, model, meta):
    import torch

    folder = ROOT / label
    folder.mkdir(exist_ok=True)
    if (folder / "summary.json").exists():
        raise ValueError("occupied destination")
    b, c, d = actor_files(folder)
    model.export(b, False, label)
    model.export(c, True, label)
    model.export(d, False, label, draft=True)
    torch.save({"model": model.state_dict()}, folder / "joint.pt")
    out = dict(
        label=label,
        config=config(),
        **meta,
        actors=list(map(digest, (b, c, d))),
        checkpoint=digest(folder / "joint.pt"),
    )
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    tmp.replace(folder / "summary.json")
    validate(label)
    print("saved", label, flush=True)


def fit(label, batches, info):
    import torch

    from loom_net import groups

    model, _ = restore()
    model.eval()
    par = groups(model)
    original = {k: [p.detach().clone() for p in layer] for k, layer in par.items()}
    col = LABELS.index(label)
    opt = torch.optim.Adam([{"params": v, "lr": RATE[k]} for k, v in par.items()])
    trajectory = []
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True)
        out = objective(model, batches, col, True)
        trajectory.append(out)
        print(label, i, out, flush=True)
        if any(out[k][1] > LIMIT[k] for k in ROUTES):
            break
        opt.step()
    else:
        out = objective(model, batches, col, False)
        trajectory.append(out)
    for _ in range(6):
        if all(out[k][1] <= LIMIT[k] for k in ROUTES):
            break
        factor = {
            k: min(1.0, (0.91 * LIMIT[k] / max(out[k][1], 1e-10)) ** 0.5)
            for k in ROUTES
        }
        factor["build"] = factor["draft"] = min(factor["build"], factor["draft"])
        with torch.no_grad():
            for k, layer in par.items():
                for p, x in zip(layer, original[k], strict=True):
                    p.lerp_(x, 1 - factor[k])
        out = objective(model, batches, col, False)
        trajectory.append(out)
        print(label, "contract", factor, out, flush=True)
    if not all(-1e-6 <= out[k][1] <= LIMIT[k] for k in ROUTES):
        raise ValueError("excessive change")
    move = {
        name: float((p.detach() - x).norm())
        for k, layer in par.items()
        for p, x in zip(layer, original[k], strict=True)
        for name, v in model.named_parameters()
        if p is v
    }
    counts = {k: sum(p.numel() for p in layer) for k, layer in par.items()}
    if not all(v > 0 for v in move.values()):
        raise ValueError("trainable parameter unchanged")
    save(
        label,
        model,
        {
            "training": info,
            "params": counts,
            "movement": move,
            "path": trajectory,
            "final": out,
        },
    )


if __name__ == "__main__":
    import torch

    from loom_batches import check, pack

    torch.set_num_threads(3)
    data, info = prepare()
    print(info, flush=True)
    batches = pack(data)
    del data
    info["errors"] = check(restore()[0].eval(), batches)
    print("verified", info["errors"], flush=True)
    for name in reversed(LABELS):
        if (ROOT / name / "summary.json").exists():
            if validate(name)["training"] != info:
                raise ValueError("inconsistent sample")
        else:
            fit(name, batches, info)
