"""Pool two actors at matched menus, without changing either joint PPO checkpoint."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import cascade_fit
import compass_fit
from accord_collect import OUT, audit, legacy_check
from accord_trial import ROOT, validate_split
from cascade_reward import Cascade
from compass_data import dataset
from soft_fit import actor_files
from switch_fit import restore
from v9_collect import ROLES, digest, read
from vector_pilot import SOURCE, inputs

ARMS = {"paired_win": ("win", 1.0), "accord": ("cascade", 1.0)}
BASE = {"win": compass_fit.ROOT, "cascade": cascade_fit.ROOT}


def checkpoint(obj):
    return BASE[obj] / ("joint-" + obj + ".pt")


def sources():
    paths = [
        SOURCE / "config.json",
        *(p for _, _, p in inputs()),
        OUT / "config.json",
        OUT / "roots.json",
        *sorted(OUT.glob("*.gz")),
    ]
    return sha256(b"".join(bytes.fromhex(digest(p)) for p in paths)).hexdigest()


def manifest():
    return {
        **cascade_fit.manifest(),
        "joint": {k: digest(checkpoint(k)) for k in BASE},
        "supplement": sources(),
        "actor_mix": 0.5,
    }


def validated(label="accord"):
    d = compass_fit.validated(label, root=ROOT, arms=ARMS, config=manifest)
    obj = ARMS[label][0]
    ref = (compass_fit if obj == "win" else cascade_fit).validated(obj)
    if (
        any(d[k] != ref[k] for k in ("updates", "training"))
        or d["actors"][:2] != ref["actors"][:2]
        or d["actors"][2] == ref["actors"][2]
    ):
        raise ValueError("expected identical PPO and different ranking head")
    return d


def score(rows, i, act, rule, shape, first=0):
    y = np.full(shape, np.nan)
    for g in rows:
        idx, a, rep, j, n = g["fork"]
        if idx != i:
            continue
        r = rep - first
        if (
            a != act
            or n != shape[1]
            or not 0 <= r < shape[0]
            or not 0 <= j < n
            or not np.isnan(y[r, j, 0])
        ):
            raise ValueError("unpaired action")
        y[r, j] = [float(g["won"]), rule.base.target(g), rule.target(g)]
    if (
        not np.isfinite(y).all()
        or np.any(y < 0)
        or np.any(y[:, :, 1] > y[:, :, 0])
        or np.any(y[:, :, 2] > y[:, :, 0])
    ):
        raise ValueError("incomplete continuation")
    return y


def training():
    return paired_data(Cascade)[1:]


def paired_data(scorer, *, build=dataset):
    validate_split()
    roots = audit()
    legacy_check()
    keys = []
    sample, menus, guards, info = build(
        scorer=scorer, observe_menu=lambda p, i: keys.append((p, i))
    )
    rules = {k: scorer(k) for k in ROLES}
    pooled = []
    for (path, i), (role, act, group, row, grid, opts) in zip(keys, menus, strict=True):
        other = None
        if group == "repeat":
            other = SOURCE / path.name
        elif group == "new" and roots.get(path.stem) == i:
            other = OUT / path.name
        if other is not None:
            alt = score(read(other)[1:], i, act, rules[role], grid.shape)
            grid = np.concatenate([grid, alt])
        pooled.append((role, act, group, row, grid, opts))
    if sum(len(m[4]) > 1 for m in pooled) != 71:
        raise ValueError("incomplete crossover")
    return sample, keys, menus, pooled, guards, info


def fit(menus, guards, info):
    import torch

    for label, (obj, _) in ARMS.items():
        ref = (compass_fit if obj == "win" else cascade_fit).validated(obj)
        if info != ref["training"]:
            raise ValueError("PPO sample drift")
        if (ROOT / label / "summary.json").exists():
            validated(label)
            continue
        model, opt = restore()
        state = torch.load(checkpoint(obj), map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        project = BASE[obj].name
        with TemporaryDirectory() as tmp:
            files = actor_files(Path(tmp))
            for j, combat in enumerate((False, True)):
                model.export(files[j], combat, project + "-" + obj)
            with torch.no_grad():
                draft = deepcopy(model)
                draft.base.head_ooc.out = draft.draft_out
                draft.draft_out.weight.add_(state["correction"])
                draft.export(files[2], False, project + "-" + obj + "-draft")
            if [digest(p) for p in files] != ref["actors"]:
                raise ValueError("previous fit could not be reconstructed")
        compass_fit.export_rank(
            model,
            opt,
            ref["updates"],
            menus,
            guards,
            info,
            obj,
            root=ROOT,
            arms=ARMS,
            config=manifest,
            project=project,
        )
        validated(label)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    _, _, pooled, guards, info = training()
    print(
        "menus",
        len(pooled),
        "suffixes",
        sum(m[4].shape[0] * m[4].shape[1] for m in pooled),
        flush=True,
    )
    fit(pooled, guards, info)
