"""Increase graph influence at the decision head. No graph lookup at deployment."""

import json
from pathlib import Path

import numpy as np

from g4_data import load
from g4_fit import safe
from kg_fit import actor_files, parent, step
from kg_rank import ranked_logits
from kg_run import ROLES, ROOT, TRAIN, check, digest, inspect, read, write

MORE = (("edge3", 3, False), ("edge6", 6, False), ("edgeperm", 6, True))
STEPS = 8


def support():
    out = {}
    src = check("parent", 0, True)
    for h, hero in enumerate(ROLES):
        for s in TRAIN:
            (g,) = read(src / f"{hero}-{s}.gz")
            for i, (k, _, _) in inspect(g, 0, True).items():
                out[(h, s), i] = k
    return out


def shuffle(k, kinds, rng):
    a = np.flatnonzero(kinds == 17)
    y = k.copy()
    y[a] = rng.permutation(y[a])
    return y


def teacher(net, parts, prior, lam, perm):
    import torch

    from loom_net import forward

    with torch.no_grad():
        for b in parts:
            z = forward(net, b)[0]
            b["reference"] = z.log_softmax(1)
            if b["route"]:
                continue
            for r, (key, i) in enumerate(b["ids"]):
                k = prior[key, i]
                n = len(k)
                if b["legal"][r].sum() != n:
                    raise ValueError("incorrect padding")
                kinds = b["kind"][r, :n].numpy()
                if perm:
                    k = shuffle(k, kinds, np.random.default_rng([42, *key, i]))
                b["offset"][r, :n] = torch.from_numpy(k * lam)
            b["reference"] = ranked_logits(z, b).log_softmax(1)
            skip = (b["kind"] == 18) & b["legal"]
            if not torch.allclose(
                z.softmax(1)[skip], b["reference"].exp()[skip], rtol=0, atol=2e-6
            ):
                raise ValueError("teacher changed skip")
            b["offset"].zero_()


def lesson(net, parts, train):
    import torch

    from loom_net import forward

    sums = np.zeros(2)
    with torch.set_grad_enabled(train):
        for b in parts:
            k = b["route"]
            ref = b["reference"]
            lp = forward(net, b)[0].log_softmax(1)
            loss = (ref.exp() * (ref - lp)).sum(1) @ b["weight"]
            sums[k] += loss.item()
            if train:
                ((1 if k == 0 else 3) * loss).backward()
    return sums.tolist()


def fit(arm, lam, perm, parts, prior):
    import torch

    from loom_net import groups

    net = parent()
    source = ROOT / "edgelink"
    net.load_state_dict(
        torch.load(source / "joint.pt", weights_only=True, map_location="cpu")["model"]
    )
    teacher(net, parts, prior, lam, perm)
    g = groups(net)
    # The graph is a soft teacher for card ranking only. Freeze the attention projections
    # to preserve the edge task. Never optimize the combat reward on the teacher.
    net.build_last.qkv.requires_grad_(False)
    opt = torch.optim.Adam(
        [{"params": g["build"], "lr": 0.000045}, {"params": g["draft"], "lr": 0.0006}]
    )
    hist = []
    selected = None
    for i in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        rec = step(net, parts, False)
        rec["kl_teacher"] = lesson(net, parts, i < STEPS)
        rec["pass"] = safe(rec)
        print(
            arm,
            i,
            rec["kl_teacher"],
            [r[1] for r in rec["values"]],
            rec["pass"],
            flush=True,
        )
        if rec["pass"] and (
            selected is None or rec["kl_teacher"][0] < hist[selected]["kl_teacher"][0]
        ):
            selected = i
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
        hist.append(rec)
        if i < STEPS:
            opt.step()
    if not selected:
        raise ValueError("no safe improvement")
    net.load_state_dict(best)
    out = ROOT / arm
    out.mkdir(exist_ok=True)
    files = actor_files(out)
    for i, path in enumerate(files):
        net.export(path, i == 1, arm, draft=i == 2)
    torch.save({"model": net.state_dict()}, out / "joint.pt")
    report = json.loads((source / "summary.json").read_text())
    report.update(
        parent=report["actors"],
        actors=list(map(digest, files)),
        transfer={
            "scale": lam,
            "shuffled": perm,
            "source": digest(Path(__file__)),
            "history": hist,
            "selected": selected,
        },
    )
    write(out / "summary.json", report)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(3)
    parts = [b for b in load(parent())[0] if b["route"] != 2]
    prior = support()
    for experiment in MORE:
        fit(*experiment, parts, prior)
