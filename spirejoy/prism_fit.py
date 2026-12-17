"""Joint on-policy terminal update of build, draft and combat readouts."""

import json
from pathlib import Path

import numpy as np

from prism_cache import ROUTES, files
from prism_collect import BINARY, ROOT, TRAIN
from prism_data import by_route, prepare_rows
from prism_solver import BUDGET, Route
from pulse_reward import REFERENCE
from soft_fit import actor_files
from switch_collect import ALT
from switch_fit import restore
from v9_collect import ACTOR, ROLES, digest
from v9_data import decode

LABELS = ("binary", "prism")


def config():
    return {
        "simulator": digest(ACTOR),
        "collector": digest(BINARY),
        "reference": digest(REFERENCE),
        "parent": digest(ALT / "joint.pt"),
        "sources": {
            k: digest(Path(k + ".py"))
            for k in (
                "prism_collect",
                "prism_cache",
                "prism_data",
                "prism_solver",
                "prism_fit",
                "delta_data",
                "v9_score",
                "v8_model",
                "v9_data",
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
        or d["alpha"] != (0 if label == "binary" else 0.8)
        or not 0 <= d["projection_error"] <= 0.003
        or any(
            not -1.0e-7 <= d["updates"][k]["kl"] <= BUDGET[k]
            or not d["updates"][k]["gain"] > 0
            for k in ROUTES
        )
    ):
        raise ValueError("invalid terminal policy")
    return d


def check(model, steps):
    """Compare actual post-update logits and the linearized solver on full menus."""
    import torch

    from v8_model import pack

    err = 0.0
    for role in ROLES:
        path, (_, source, _) = files(role, TRAIN[0])
        rows = list(decode(source))
        with np.load(path, allow_pickle=False) as d:
            idx, offsets, route, logit, temp, x = [
                d[k] for k in ("idx", "offsets", "route", "logit", "temp", "x")
            ]
        for i, k in enumerate(ROUTES):
            which = np.flatnonzero(route == i)[:16]
            if not len(which):
                raise ValueError("unverified route")
            batch = pack([rows[idx[j]] for j in which])
            with torch.no_grad():
                z = model(batch, i == 2)[0].numpy()
            for u, j in enumerate(which):
                a, b = offsets[j : j + 2]
                observed = z[u, : b - a] / temp[j]
                expected = logit[a:b] + x[a:b] @ steps[k] / temp[j]
                diff = float(np.abs(observed - expected).max())
                if not np.isfinite(diff) or diff > 0.003:
                    raise ValueError(f"updated policy mismatch: {diff}")
                err = max(diff, err)
    return err


def save(label, steps, updates, info):
    import torch

    folder = ROOT / label
    if (folder / "summary.json").exists():
        if validate(label)["training"] != info:
            raise ValueError("different training sample")
        return
    model, _ = restore()
    model.eval()
    heads = [model.draft_out, model.base.head_ooc.out, model.base.head_combat.out]
    with torch.no_grad():
        for k, head in zip(ROUTES, heads, strict=True):
            head.weight.add_(torch.from_numpy(steps[k]).to(head.weight))
    err = check(model, steps)
    folder.mkdir(exist_ok=True)
    b, c, d = actor_files(folder)
    model.export(b, False, label)
    model.export(c, True, label)
    model.export(d, False, label, draft=True)
    torch.save({"model": model.state_dict()}, folder / "joint.pt")
    out = {
        "label": label,
        "config": config(),
        "alpha": 0 if label == "binary" else 0.8,
        "training": info,
        "updates": updates,
        "projection_error": err,
        "actors": list(map(digest, (b, c, d))),
        "checkpoint": digest(folder / "joint.pt"),
    }
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    tmp.replace(folder / "summary.json")
    validate(label)
    print("saved", label, err, flush=True)


def main():
    import torch

    torch.set_num_threads(2)
    pool, info = prepare_rows()
    print(info, flush=True)
    info["baseline"] = {}
    steps = {k: {} for k in LABELS}
    log = {k: {} for k in LABELS}
    for name in ROUTES:
        batch, info["baseline"][name] = by_route(pool, name)
        solver = Route(batch)
        for col, label in enumerate(LABELS):
            steps[label][name], log[label][name] = solver.optimize(name, col)
            print(label, name, log[label][name], flush=True)
        del solver, batch
    for label in LABELS:
        save(label, steps[label], log[label], info)


if __name__ == "__main__":
    main()
