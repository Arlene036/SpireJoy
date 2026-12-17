"""A matched PPO experiment with an independent final projection for reward menus."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from pulse_fit import ARMS, EPOCHS, LR, SEED, STARTS, SWEEP
from pulse_reward import REFERENCE, Pulse
from v9_collect import ACTOR, PARENT, ROLES, collect, digest, weights

ROOT = Path("runs/soft")
SOURCE = ROOT / "sweep"
DRAFT = ROOT / "initial.e2ew"
SCALE = 8


def initialize(scale=SCALE):
    from v9_train import restore

    model, opt = restore(PARENT)
    layer = deepcopy(model.base.head_ooc.out)
    for p in layer.parameters():
        p.detach().div_(scale)
    model.draft_out = layer
    opt.add_param_group({"params": layer.parameters()})
    return model, opt


def setup():
    import torch

    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True, parents=True)
    model, _ = initialize()
    tmp = DRAFT.with_suffix(".tmp")
    model.export(tmp, False, "soft-start", draft=True)
    if DRAFT.exists() and digest(tmp) != digest(DRAFT):
        raise ValueError("changed initialization")
    tmp.replace(DRAFT)
    print("draft", digest(DRAFT), flush=True)


def gather(jobs):
    setup()
    collect(SOURCE, weights(PARENT), STARTS, "sweep", jobs, draft=DRAFT)


def check(path, files, starts, mode):
    meta = json.loads((path / "config.json").read_text())
    if meta != [mode, digest(ACTOR), *map(digest, files), list(starts)] or {
        f.stem for f in path.glob("*.gz")
    } != {f"{k}-{s}" for k in ROLES for s in starts}:
        raise ValueError("incomplete or stale policy manifest")
    return meta[1:-1]


DRAFT_LR = 0.0012
SCALES = {"cold": 1, "soft": SCALE}
BUDGET = 15


def batch(model, mode):
    from soft_trial import verify_parity
    from v9_train import prepare
    from video_rules_audit import check_manifest

    if mode == "soft":
        src = SOURCE
        manifest = check(src, [*weights(PARENT), DRAFT], STARTS, "sweep")
    elif mode == "cold":
        src = SWEEP
        manifest = check_manifest(src, "sweep", STARTS)
        if manifest[1:] != [digest(p) for p in weights(PARENT)]:
            raise ValueError("incorrect collector")
        verify_parity()
    else:
        raise ValueError("unknown scale")
    tasks = [(role, i, src / f"{role}-{i}.gz") for i in STARTS for role in ROLES]
    data, menus, info = prepare(
        tasks,
        model,
        None,
        SEED,
        BUDGET,
        taste={k: Pulse(k) for k in ROLES},
        sweep=True,
        complete_return=True,
    )
    if (
        len(menus) != len(tasks)
        or len(data) != 8
        or any(len(g) != len(STARTS) * BUDGET for g in data.values())
    ):
        raise ValueError("invalid trajectory count")
    if info["options"] != info["suffixes"]:
        raise ValueError("missing intervention")
    fingerprint = sha256()
    for key in sorted(data):
        for r in data[key]:
            fingerprint.update(r["h"].tobytes())
            fingerprint.update(r["logits"].tobytes())
            fingerprint.update(bytes([r["a"]]))
    files = sha256()
    for _, _, f in tasks:
        for ext in (".gz", ".bin", ".bin.h"):
            files.update(bytes.fromhex(digest(f.with_suffix(ext))))
    info.update(
        manifest=manifest,
        draws_sha256=fingerprint.hexdigest(),
        source_sha256=files.hexdigest(),
    )
    return data, menus, info


def actor_files(folder):
    return [*weights(folder), folder / "draft.e2ew"]


def validated(label):
    mode, key = label.split("_")
    folder = ROOT / label
    d = json.loads((folder / "summary.json").read_text())
    if (
        d["alpha"] != ARMS[key]
        or d["scale"] != SCALES[mode]
        or d["label"] != label
        or d["learning_rates"] != [LR, DRAFT_LR]
        or d["actors"] != [digest(f) for f in actor_files(folder)]
        or d["reference"] != digest(REFERENCE)
        or d["parent"] != digest(PARENT / "joint.pt")
        or len(d["epochs"]) != EPOCHS
        or not all(0 <= e["shift"]["kl"] < 0.03 for e in d["epochs"])
        or any(e["ppo"]["draws"] != len(STARTS) * 8 * BUDGET for e in d["epochs"])
    ):
        raise ValueError("unexpected policy or update budget")
    return d


def train(mode):
    import torch

    from pulse_fit import fork_gradient
    from v9_train import merge, post_menu, ppo

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    scale = SCALES[mode]
    data, menus, info = batch(initialize(scale)[0], mode)
    print("batch", mode, info, flush=True)
    for key, alpha in ARMS.items():
        label = mode + "_" + key
        folder = ROOT / label
        if (folder / "summary.json").exists():
            if validated(label)["training"] != info:
                raise ValueError("incompatible data on restart")
            continue
        model, opt = initialize(scale)
        for group in opt.param_groups:
            group["lr"] = LR
        opt.param_groups[-1]["lr"] = DRAFT_LR
        epochs = []
        for i in range(EPOCHS):
            grad, fork = fork_gradient(model, menus, alpha, first=i == 0)
            update = ppo(model, data, alpha, replay=i > 0)
            diag = merge(model, opt, grad)
            shift = post_menu(model, menus)
            print(label, i + 1, shift, flush=True)
            if not 0 <= shift["kl"] < 0.03:
                raise ValueError("policy moved beyond trust limit")
            epochs.append(
                {"ppo": update, "fork": fork, "gradient": diag, "shift": shift}
            )
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": model.state_dict(), "optimizer": opt.state_dict()},
            folder / "joint.pt",
        )
        model.export(folder / "build.e2ew", False, label)
        model.export(folder / "combat.e2ew", True, label)
        model.export(folder / "draft.e2ew", False, label, draft=True)
        doc = {
            "label": label,
            "alpha": alpha,
            "scale": scale,
            "learning_rates": [LR, DRAFT_LR],
            "reference": digest(REFERENCE),
            "parent": digest(PARENT / "joint.pt"),
            "training": info,
            "epochs": epochs,
            "actors": [digest(f) for f in actor_files(folder)],
        }
        tmp = folder / "summary.tmp"
        tmp.write_text(json.dumps(doc, indent=2, allow_nan=False))
        tmp.replace(folder / "summary.json")
        validated(label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["collect", *SCALES])
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.mode == "collect":
        gather(args.jobs)
    else:
        train(args.mode)
