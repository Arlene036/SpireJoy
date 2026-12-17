"""Joint PPO, with an optional training-only forecast of all legal options."""

import argparse
import json
from pathlib import Path

from pulse_reward import REFERENCE
from soft_fit import actor_files
from stride_collect import BINARY, ROOT, TRAIN, actors
from stride_data import FIT, dataset
from stride_forecast import gradients
from switch_collect import ALT
from switch_fit import restore
from tempo_data import ppo_targets
from v9_collect import ACTOR, digest

LABELS = ("binary", "joint", "stride")
STEPS = 3
MAX_KL = 0.03


def config():
    return {
        "simulator": digest(ACTOR),
        "collector": digest(BINARY),
        "reference": digest(REFERENCE),
        "parent": digest(ALT / "joint.pt"),
        "sources": {
            k: digest(Path(k + ".py"))
            for k in (
                "stride_collect",
                "stride_data",
                "stride_events",
                "stride_forecast",
                "stride_fit",
                "delta_data",
                "v9_train",
                "tempo_data",
                "v9_score",
                "pulse_reward",
                "cascade_reward",
                "reprise_reward",
                "duet_reward",
            )
        },
    }


def validate(label):
    folder = ROOT / label
    d = json.loads((folder / "summary.json").read_text())
    if (
        label not in LABELS
        or label != d["label"]
        or d["config"] != config()
        or d["actors"] != list(map(digest, actor_files(folder)))
        or digest(folder / "joint.pt") != d["checkpoint"]
        or len(d["updates"]) != STEPS
        or d["alpha"] != (0 if label == "binary" else 0.8)
        or any(
            not -1e-6 <= v["shift"]["kl"] <= MAX_KL
            or (v["forecast"] is not None) != (label == "stride")
            or v["ppo"]["draws"] != sum(d["training"]["sample"].values())
            for v in d["updates"]
        )
    ):
        raise ValueError("unverified policy")
    return d


def fit(label, shared):
    import torch

    from v9_train import merge, post_menu, ppo

    sample, panel, info = shared
    folder = ROOT / label
    if (folder / "summary.json").exists():
        if validate(label)["training"] != info:
            raise ValueError("training data changed")
        return
    model, opt = restore()
    model.train()
    alpha = 0 if label == "binary" else 0.8
    batches = ppo_targets(model, sample, "win" if not alpha else "duet")
    guard = [(role, row, None) for _, role, _, row, _ in panel]
    updates = []
    for step in range(STEPS):
        p = ppo(model, batches, alpha, replay=step > 0)
        grad, loss = gradients(model, panel) if label == "stride" else ({}, None)
        norms = merge(model, opt, grad)
        shift = post_menu(model, guard)
        if not -1e-6 <= shift["kl"] <= MAX_KL:
            raise ValueError(f"KL limit exceeded {shift}")
        if label == "stride" and not (norms["coef"] > 0 and norms["fork_norm"] > 0):
            raise ValueError("no auxiliary signal")
        updates.append({"ppo": p, "forecast": loss, "merge": norms, "shift": shift})
        print(label, step + 1, shift, loss, flush=True)
    folder.mkdir(exist_ok=True)
    files = actor_files(folder)
    model.export(files[0], False, label)
    model.export(files[1], True, label)
    model.export(files[2], False, label, draft=True)
    torch.save(
        {"model": model.state_dict(), "optimizer": opt.state_dict()},
        folder / "joint.pt",
    )
    d = {
        "label": label,
        "alpha": alpha,
        "updates": updates,
        "training": info,
        "config": config(),
        "actors": list(map(digest, files)),
        "checkpoint": digest(folder / "joint.pt"),
    }
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    tmp.replace(folder / "summary.json")
    validate(label)


def inputs():
    expected = ["train", *map(digest, [BINARY, *actors()]), list(TRAIN)]
    if json.loads((ROOT / "train/config.json").read_text()) != expected:
        raise ValueError("wrong data collector")
    return dataset(FIT)


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser()
    cli.add_argument("labels", nargs="+", choices=LABELS)
    args = cli.parse_args()
    torch.set_num_threads(2)
    data = inputs()
    print("training", data[-1], flush=True)
    for label in args.labels:
        fit(label, data)
