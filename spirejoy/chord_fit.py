"""Paired end-of-run PPO with projected fork comparisons and a constrained readout."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import weave_fit
from chord_extend import EXTRA, NEW, PROGRAM, ROOT
from chord_loss import ANCHOR, GAIN, RIDGE, adjust, batch, fork_loss
from junction_collect import TRAIN_REPS
from junction_data import FIT
from junction_loss import COEFFICIENT, SMOOTH
from loom_fit import LIMIT, RATE, STEPS, objective
from relay_cache import model_for, wait_for
from soft_fit import actor_files
from v9_collect import digest

LABELS = ("binary", "chord")


def config(label):
    c = weave_fit.config()
    c.update(
        objective_column=LABELS.index(label),
        ranking=COEFFICIENT,
        smoothing=SMOOTH,
        streams=TRAIN_REPS,
        extra=EXTRA,
        augmentation=digest(NEW),
        gain=GAIN,
        anchor=ANCHOR,
        ridge=RIDGE,
        comparisons=digest(FIT),
        collector=digest(PROGRAM),
    )
    for stem in (
        "junction_collect",
        "junction_data",
        "junction_loss",
        "chord_extend",
        "chord_loss",
        "chord_fit",
    ):
        c["sources"][stem] = digest(Path(stem + ".py"))
    return c


def valid_step(t):
    return t["ranking"] == 0 and all(
        -1e-6 <= t[k][1] <= limit for k, limit in LIMIT.items()
    )


def validate(label):
    folder = ROOT / label
    d = json.loads((folder / "summary.json").read_text())
    weave_fit.check_comparator(d["training"])
    if not (
        d["label"] == label
        and d["config"] == config(label)
        and d["actors"] == list(map(digest, actor_files(folder)))
        and d["checkpoint"] == digest(folder / "joint.pt")
        and len(d["path"]) == STEPS + 2
        and 0 < d["solve"]["fraction"] <= 1
        and abs(d["solve"]["after"]["slope"] - 1) < 1e-5
        and abs(d["solve"]["after"]["kl"] - d["final"]["draft"][1]) < 1e-5
        and d["final"] == d["path"][-1]
        and all(valid_step(t) and 0 < t["comparison"] < 100 for t in d["path"])
        and all(v > 0 for v in d["delta"].values())
        and all(0 <= v <= 0.003 for v in (*d["training"]["errors"], *d["menu_errors"]))
    ):
        raise ValueError("invalid paired fit")
    return d


def fit(label, rows, info, pairs):
    import torch

    from loom_batches import check
    from loom_net import groups

    folder = ROOT / label
    if (folder / "summary.json").exists():
        if validate(label)["training"] != info:
            raise ValueError("mismatched natural sample")
        return
    cfg = config(label)
    col = LABELS.index(label)
    model = model_for("binary")
    params = groups(model)
    before = {k: [w.detach().clone() for w in v] for k, v in params.items()}
    opt = torch.optim.Adam([{"params": v, "lr": RATE[k]} for k, v in params.items()])
    err = check(model, [pairs[0]])
    history = []
    snapshot = None
    for j in range(STEPS + 1):
        train = j < STEPS
        for trial in range(7):
            opt.zero_grad(set_to_none=True)
            t = objective(model, rows, col, train)
            if valid_step(t):
                break
            if snapshot is None:
                raise ValueError("bad initial KL")
            with torch.no_grad():
                for k, v in params.items():
                    for p, q in zip(v, snapshot[k], strict=True):
                        p.lerp_(q, 0.5)
        else:
            raise ValueError("unsafe step")
        t["halvings"] = trial
        t["comparison"] = fork_loss(model, pairs, col, train)
        history.append(t)
        print(label, j, t, flush=True)
        if train:
            snapshot = {k: [w.detach().clone() for w in v] for k, v in params.items()}
            opt.step()
    result = adjust(model, rows, pairs, col)
    print(label, "solve", result, flush=True)
    post = {**history[-1]}
    post["draft"] = objective(model, (b for b in rows if b["route"] == 0), col, False)[
        "draft"
    ]
    post["comparison"] = fork_loss(model, pairs, col, False)
    if not valid_step(post) or abs(result["after"]["slope"] - 1) >= 1e-5:
        raise ValueError("unsafe readout")
    history.append(post)
    delta = {
        k: max(
            (p.detach() - q).abs().max().item()
            for p, q in zip(v, before[k], strict=True)
        )
        for k, v in params.items()
    }
    if cfg != config(label):
        raise ValueError("fit inputs changed")
    folder.mkdir(exist_ok=True)
    for i, path in enumerate(actor_files(folder)):
        model.export(path, i == 1, label, draft=i == 2)
    torch.save({"model": model.state_dict()}, folder / "joint.pt")
    d = {
        "label": label,
        "config": cfg,
        "actors": list(map(digest, actor_files(folder))),
        "checkpoint": digest(folder / "joint.pt"),
        "training": info,
        "menu_errors": err,
        "delta": delta,
        "solve": result,
        "path": history,
        "final": history[-1],
    }
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(d, allow_nan=False, indent=2) + "\n")
    tmp.replace(folder / "summary.json")
    validate(label)
    print("saved", label, flush=True)


def main(timeout):
    import torch

    from loom_batches import check

    torch.set_num_threads(2)
    with TemporaryDirectory(dir=ROOT) as f:
        rows, stats, _ = weave_fit.prepare(Path(f))
        weave_fit.check_comparator(stats)
        stats["errors"] = check(model_for("binary"), rows)
        print("natural batch checked", stats["errors"], flush=True)
        wait_for(NEW, timeout)
        pairs = batch()
        for label in LABELS:
            fit(label, rows, stats, pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--timeout", type=int, default=0)
    main(cli.parse_args().timeout)
