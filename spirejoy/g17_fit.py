"""Aligned joint PPO with optional post-intervention practice in each tower."""

import json
import sys
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from g7_fit import attach
from g8_data import targets
from g10_edges import bind
from g15_collect import ROOT
from g15_fit import GAIN, STEPS, explore, sources
from g15_model import mapped
from g16_factorial import aligned, fit, network, panel
from g16_overlap import PACKAGE
from g17_collect import (
    DATA,
    OUT,
    ROLES,
    START,
    TRAIN,
    WEIGHT,
    digest,
    protocol,
    read,
    write,
)
from g17_data import LABELS, route, split_rows
from kg_fit import actor_files, batches
from v9_data import decode

# Reward column and PPO routes with equal natural and post-action mass.
ARMS = {
    "guide": (2, (0, 1, 2)),
    "win": (0, (0, 1, 2)),
    "standard": (2, ()),
    "combat": (2, (2,)),
    "first": (2, (0, 1, 2)),
}
RECEIPT = Path("results/graph17-training.json")


def model(key):
    return f"g17_{key}"


def meta(key):
    folder = ROOT / model(key)
    col, routes = ARMS[key]
    return {
        "key": key,
        "payment": col,
        "first": digest(Path("results/graph17-first.json")) if key == "first" else None,
        "suffix_routes": list(routes),
        "steps": STEPS,
        "training": digest(RECEIPT),
        "optimizer": sources(),
        "code": {
            f: digest(Path(f))
            for f in (
                "g17_fit.py",
                "g16_factorial.py",
                "g17_data.py",
                "g17_collect.py",
                "g17_first.py",
            )
        },
        "actors": [digest(f) for f in actor_files(folder)],
        "state": digest(folder / "joint.pt"),
        "config": digest(folder / "relation.json"),
    }


def validated(key):
    if meta(key) != json.loads((ROOT / model(key) / "summary.json").read_text()):
        raise ValueError("training receipt changed")
    return json.loads((ROOT / model(key) / "relation.json").read_text())


def export(key, history, net, w, gate, edge, mixer, scale):
    import torch

    base = ROOT / model(key)
    base.mkdir(exist_ok=True)
    for i, f in enumerate(actor_files(base)):
        net.export(f, i == 1, model(key), draft=i == 2)
    tensors = {
        "edge": edge.detach(),
        "adapter": w.detach(),
        "gate": gate.detach(),
        "mixer": mixer.detach(),
    }
    torch.save({**tensors, "model": net.state_dict()}, base / "joint.pt")
    write(
        base / "relation.json",
        {
            "rotate": False,
            "gain": GAIN,
            "scale": scale,
            "lambda": WEIGHT,
            **{
                ("projection" if k == "adapter" else k): v.tolist()
                for k, v in tensors.items()
            },
        },
    )
    write(base / "summary.json", meta(key))
    write(
        Path(f"results/graph17-fit-{key}.json"), {"meta": meta(key), "steps": history}
    )


def signed_payoff(pay, rep, action):
    """Leave the sampled policy stream out of its own baseline, conditional on the root action."""
    if rep not in (1, 2) or pay.ndim != 3 or pay.shape[0] != 2:
        raise ValueError("expected exactly two independent suffix streams")
    return pay[rep - 1, action] - pay[2 - rep, action]


def branch_data(net, seeds=TRAIN):
    """Create separate batches. Only voluntary decisions appear in the stored suffix sample."""
    if seeds == TRAIN:
        info = json.loads(RECEIPT.read_text())
        if (
            info["plan"] != protocol()
            or info["records"] != digest(OUT / "receipts.json")
            or info["labels"] != digest(Path("g17_data.py"))
            or info["reward"] != digest(PACKAGE)
        ):
            raise ValueError("audit mismatch")
        records = json.loads((OUT / "receipts.json").read_text())
    pay, pairs, raw, menus = {}, {}, {}, {}
    items = []
    count = Counter()
    moments = defaultdict(list)
    for s in seeds:
        for h, role in enumerate(ROLES):
            key = h, s
            src = DATA / f"{role}-{s}.gz"
            binary = src.with_suffix(".bin")
            log = LABELS / (src.stem + ".json")
            info = json.loads(log.read_text())
            if info["inputs"] != [digest(src), digest(binary)] or (
                seeds == TRAIN and records[src.stem] != digest(log)
            ):
                raise ValueError("unvalidated training input")
            pay[key] = info["natural"]
            roots = {int(k): np.asarray(v) for k, v in info["roots"].items()}
            for i, y in roots.items():
                pairs[key, i] = y.mean(0)
            _, *lines = read(src)
            for b, rows in split_rows(lines, decode(binary)):
                i, _, rep, a, _ = b["fork"]
                d = signed_payoff(roots[i], rep, a)
                # The stream shares the same forced opening with its twin,
                # and uses a separate policy RNG after that action.
                contexts = {
                    idx: (deck, offers, act)
                    for (act, _, offers, _, idx), (_, deck, *_) in zip(
                        b["picks"], b["kg"], strict=True
                    )
                }
                for r in rows:
                    if r["n_classes"] < 2:
                        continue
                    k = route(r)
                    index = key, r["index"]
                    if k == 0:
                        if index in raw:
                            raise ValueError("duplicate draft")
                        raw[index] = r
                        menus[index] = contexts[r["index"]]
                    items.append(
                        {
                            "key": key,
                            "raw": r,
                            "route": k,
                            "bias": np.zeros_like(r["logits"]),
                            "adv": d,
                        }
                    )
                    count[h, k] += 1
                    moments[h, k].append(d)
    rms = {k: np.sqrt(np.mean(np.square(v), axis=0)) for k, v in moments.items()}
    for t in items:
        group = t["key"][0], t["route"]
        t["weight"] = 0.5 / count[group]
        t["adv"] = t["adv"] / np.maximum(1e-8, rms[group])
    parts = batches(net, items)
    order = iter(sorted(items, key=lambda v: (v["route"], v["raw"]["n_tok"])))
    for j, b in enumerate(parts):
        b["ids"] = []
        for a in b["action"].tolist():
            entry = next(order)
            r = entry["raw"]
            if a != r["a"] or b["route"] != entry["route"]:
                raise ValueError("batch order")
            b["ids"].append((entry["key"], r["index"]))
        if not b["route"]:
            parts[j] = mapped(attach(b, menus), menus)
    if next(order, None) is not None:
        raise ValueError("unconsumed sample")
    bind(net, parts, raw, menus)
    return pay, pairs, parts


def combine(natural, suffix, routes, col, first=()):
    out = []
    for b in natural:
        out.append(
            {**b, "weight": b["weight"] * (0.5 if b["route"] in routes else 1.0)}
        )
    for b in suffix:
        if b["route"] in routes:
            mass = 0.25 if first and b["route"] == 2 else 0.5
            out.append({**b, "weight": b["weight"] * mass, "adv": b["adv"][:, col]})
    for b in first:
        if b["route"] != 2:
            raise ValueError("combat only")
        out.append({**b, "weight": b["weight"] * 0.25})
    for k in range(3):
        if (
            abs(sum(float(b["weight"].sum()) for b in out if b["route"] == k) - 1)
            > 1e-5
        ):
            raise ValueError("route weights")
    return out


def fit_one(key, net, natural, suffix, pay, pairs, probe, save):
    import torch

    from loom_net import forward

    col, routes = ARMS[key]
    nat = [{**b, "adv": b["adv"].clone()} for b in natural]
    targets(nat, pay, pairs, col)
    from g17_first import first_batches

    first = first_batches(net, signed_payoff) if key == "first" else ()
    parts = combine(nat, suffix, routes, col, first)
    # The ranking objective alone uses base-policy probabilities to weight
    # pairs as in Graph 16. Never change the recorded PPO denominator.
    with torch.no_grad():
        ranking = [
            {**b, "old": explore(forward(net, b)[0], b).log_softmax(1)}
            for b in nat
            if not b["route"]
        ]
    return fit(
        parts,
        ranking,
        probe,
        WEIGHT,
        WEIGHT,
        export=partial(export, key) if save else None,
    )


def main(keys):
    import torch

    torch.set_num_threads(3)
    net = network(START)[0]
    natural = aligned(net)
    pay, pairs, suffix = branch_data(net)
    probe = panel()
    for key in keys:
        if (ROOT / model(key) / "summary.json").exists():
            validated(key)
            continue
        print(key, "PPO minibatches", len(natural), len(suffix), flush=True)
        fit_one(key, net, natural, suffix, pay, pairs, probe, True)


if __name__ == "__main__":
    main(sys.argv[1:] or ARMS)
