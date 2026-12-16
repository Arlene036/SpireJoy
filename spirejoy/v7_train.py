"""Fit one continuation Transformer to all actions, with no actor imitation."""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
import torch

from v2_env import ROLES, load
from v2_net import entities
from v2_train import digest
from v4_data import TRAIN, D
from v4_explore import schedule, validate
from v4_train import AGENT, fingerprint, guard, inputs, sample
from v6_scale import balanced
from v6_train import restore as independent
from v7_data import OUT, STARTS, location, unpack
from v7_model import Policy, UnitPolicy
from v7_objective import center, objective, targets

PROTOCOL = "joint-counterfactual-1"
EPOCHS = 12


def build(*, unit=False):
    model = UnitPolicy() if unit else Policy()
    old = independent()
    model.load_state_dict({**model.state_dict(), **old.state_dict()})
    model.scale.copy_(balanced().reward_scale)
    r = np.linalg.norm(entities()[:, 0, 304:336], axis=1)
    radius = float(np.median(r[r > 0]))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid rule radius")
    model.radius.fill_(radius)
    return model.eval()


def datasets(stamp, sim, manifest, counts):
    # Reuse only the pre-existing training panel, never a benchmark trajectory.
    meta = json.loads((D / "training.json").read_text())
    for c, i, j in schedule(meta):
        path = D / "train" / "early" / meta["fingerprint"] / f"{c}-{TRAIN[i]}.gz"
        d = load(path)
        if (d["role"], d["seed"], d["agent"], d["split"]) != (c, TRAIN[i], sim, j):
            raise ValueError("Wrong training origin")
        group = validate(d, meta["fingerprint"], j)
        group.sort(key=lambda e: e["path"][j]["selected"])
        manifest.append(digest(path))
        yield c, False, j, [group]
    for i, s in enumerate(STARTS):
        for c in ROLES:
            groups = []
            for mode in (0, 1):
                path = location(stamp, c, s, mode)
                j, group = unpack(load(path), c, i, mode, stamp, sim)
                manifest.append(digest(path))
                if j is None:
                    if mode:
                        raise ValueError("Incomplete pair")
                    counts[c]["unreached"] += 1
                    break
                if mode:
                    a = groups[0][0]
                    b = group[0]
                    p = a["path"][j]
                    if (
                        not p.get("saved")
                        or p != b["path"][j]
                        or a["path"][:j] != b["path"][:j]
                        or a["trace"][: p["seen"]] != b["trace"][: p["seen"]]
                        or a["events"][: p["seen"]] != b["events"][: p["seen"]]
                    ):
                        raise ValueError("Forks do not share a prefix")
                groups.append(group)
            if groups:
                yield c, i >= 80, j, groups


@torch.no_grad()
def examples(model):
    manifest = []
    train = []
    hold = []
    counts = defaultdict(Counter)
    stamp = fingerprint(balanced())
    for c, held, j, groups in datasets(stamp, digest(AGENT), manifest, counts):
        p = groups[0][0]["path"][j]
        tag = "held" if held else ("new" if len(groups) > 1 else "legacy")
        ct = counts[c]
        ct[tag + "_menus"] += 1
        ct[tag + "_arms"] += len(groups[0]) * len(groups)
        ct[tag + "_act" + str(p["act"])] += 1
        y = torch.tensor(
            [[targets(e, p["seen"]) for e in group] for group in groups],
            dtype=torch.float32,
        )
        ct[tag + "_wins"] += int(y[:, :, 0].sum())
        ct[tag + "_mixed"] += int(0 < y[:, :, 0].sum() < y[:, :, 0].numel())
        if len(groups) > 1:
            ct[tag + "_changed_outcome"] += int((y[0, :, 0] != y[1, :, 0]).sum())
        item = sample(groups[0][0], j)
        x, own, *_ = model.components(item)
        logits = item[-1]
        ref = 0.55 * 1.45 * ((logits - logits.max()) / 2.5).asinh()
        # Every menu contributes once. Multiple continuations estimate its expectation.
        (hold if held else train).append((x, y.mean(0), own, ref, item[2][item[3]], c))
    return (
        train,
        hold,
        {
            "counts": dict(counts),
            "source": stamp,
            "manifest": sha256("".join(manifest).encode()).hexdigest(),
        },
    )


def batches(rows):
    sizes = defaultdict(list)
    for x, y, *_ in rows:
        sizes[len(x)].append((x, y))
    blocks = []
    for size in sorted(sizes):
        items = sizes[size]
        random.shuffle(items)
        for i in range(0, len(items), 32):
            blocks.append(
                tuple(torch.stack(a) for a in zip(*items[i : i + 32], strict=True))
            )
    random.shuffle(blocks)
    return blocks


@torch.no_grad()
def evaluate(model, rows):
    scores = defaultdict(list)
    losses = []
    for x, y, own, ref, kind, c in rows:
        pred, gain = model.planner(x)
        u = y[:, 3]
        losses.append(
            [
                float(center(u).square().mean()),
                float((center(u) - gain).square().mean()),
                *list((pred - y[:, :3]).square().mean(0).tolist()),
            ]
        )
        adj = model.scale * (ref - ref.mean()).tanh()
        for label, z in {
            "base": ref,
            "independent_base": own,
            "bounded_base": own + adj,
            "independent": own + gain,
            "bounded": own + gain + adj,
        }.items():
            a = z.argmax()
            scores[label].append([y[a, 0].item(), u[a].item(), float(kind[a] == 18)])
    return {
        "menus": len(rows),
        "mean_squared_errors": dict(
            zip(
                ("null_margin", "margin", "survival", "engine", "ceiling"),
                np.mean(losses, axis=0).tolist(),
                strict=True,
            )
        ),
        "first_action": {
            label: dict(
                zip(
                    ("win", "utility", "skipped"),
                    np.mean(values, axis=0).tolist(),
                    strict=True,
                )
            )
            for label, values in scores.items()
        },
    }


def fit(model, rows):
    model.planner.train()
    opt = torch.optim.AdamW(model.planner.parameters(), lr=0.001, weight_decay=0.02)
    curve = []
    for epoch in range(EPOCHS):
        losses = []
        for x, y in batches(rows):
            opt.zero_grad()
            pred, gain = model.planner(x)
            loss = objective(pred, gain, y)
            (loss * len(x) / 32).backward()
            torch.nn.utils.clip_grad_norm_(
                model.planner.parameters(), 0.5, error_if_nonfinite=True
            )
            opt.step()
            losses.extend([float(loss.detach())] * len(x))
        curve.append(float(np.mean(losses)))
    model.eval()
    return curve


def restore(variant="v7"):
    unit = variant == "v7i-l2"
    folder = OUT / "unit" if unit else OUT
    obj = torch.load(folder / "policy.pt", weights_only=True)
    m = UnitPolicy() if unit else Policy()
    m.load_state_dict(obj["state"])
    if (
        obj["protocol"] != PROTOCOL
        or obj["inputs"] != inputs()
        or obj["agent"] != digest(AGENT)
        or obj["fingerprint"] != fingerprint(m)
        or bool(m.draft_prior)
    ):
        raise ValueError("V7 provenance mismatch")
    if variant in ("v7i", "v7i-l2"):
        m.scale.zero_()
    elif variant == "v7base":
        m.gain_scale.zero_()
    elif variant == "v7raw":
        m.gain_scale.zero_()
        m.radius.zero_()
    elif variant != "v7":
        raise ValueError("Unknown scoring rule")
    return m.eval()


def main(unit=False):
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    torch.manual_seed(7051)
    random.seed(7052)
    folder = OUT / "unit" if unit else OUT
    folder.mkdir(exist_ok=True, parents=True)
    model = build(unit=unit)
    if unit:
        model.scale.zero_()
    train, held, record = examples(model)
    if not train or not held:
        raise ValueError("Expected a held-out fork panel")
    out = dict(
        record,
        protocol=PROTOCOL,
        agent=digest(AGENT),
        inputs=inputs(),
        parent=fingerprint(independent()),
        scale=float(model.scale),
        radius=float(model.radius),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        epochs=EPOCHS,
        loss=fit(model, train),
        train=evaluate(model, train),
        held=evaluate(model, held),
        fingerprint=fingerprint(model),
    )
    torch.save({**out, "state": model.state_dict()}, folder / "policy.part")
    (folder / "policy.part").replace(folder / "policy.pt")
    labels = ("v7i-l2",) if unit else ("v7", "v7i", "v7base", "v7raw")
    out["variants"] = {k: fingerprint(restore(k)) for k in labels}
    (folder / "training.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", action="store_true", help="Fit separate L2 control")
    main(parser.parse_args().unit)
