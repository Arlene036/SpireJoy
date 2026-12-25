"""Compare policies on the exact same combat states and frozen continuations."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, STREAM, encode, identity
from g26_model import Scratch, batch
from g28_eval import POLICIES, SUBSET, contrast, lock
from g28_rollout import PRE, collect

KEYS = ("value", "clear", "hit", "absorbed", "joy")
REPORT = Path("results/graph28-panel.json")


def sample(job):
    folder, hero, opening = job
    r, rows = collect(PRE, hero, opening, STREAM, folder / f"{hero}-{opening}.bin")
    return (
        r["opening"],
        [v for v in rows if "tactics" in v],
        [v for v in rows if "edge" in v],
    )


@torch.no_grad()
def compare(rows, name):
    net = Scratch()
    net.load_state_dict(
        torch.load(POLICIES[name] / "scratch.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    errors = []
    out = []
    for i in range(0, len(rows), 32):
        chunk = rows[i : i + 32]
        b, e, z, m = batch(chunk)
        y = net(b, e).masked_fill(~m, -1e7)
        errors.append(float((y - z).abs().max()))
        for v, p, baseline in zip(chunk, y.softmax(1).numpy(), z.numpy(), strict=True):
            q = np.array([[act[k] for k in KEYS] for act in v["tactics"]])
            n = len(q)
            out.append(
                dict(zip(KEYS, (p[:n] @ q).tolist(), strict=True))
                | {
                    "changed": int(p.argmax() != baseline.argmax()),
                    "switch": int(q[:, 1].max() > q[:, 1].min()),
                    "actions": n,
                }
            )
    if name == "pre" and max(errors) > 0.0005:
        raise ValueError("combat baseline mismatch")
    return out, max(errors)


@torch.no_grad()
def draft(rows):
    """A frozen shared slate isolates the direct projection from changes in the policy."""
    data = {}
    parent = None
    for name in ("pre", "strict", "mid", "practice"):
        net = Scratch()
        net.load_state_dict(
            torch.load(
                POLICIES[name] / "scratch.pt", map_location="cpu", weights_only=True
            )
        )
        net.eval()
        stat = Counter()
        new = []
        for i in range(0, len(rows), 48):
            b, e, z, m = batch(rows[i : i + 48])
            raw = net(b, torch.zeros_like(e)).masked_fill(~m, -1e7)
            final = net(b, e).masked_fill(~m, -1e7)
            if name == "pre" and float((z - final).abs().max()) > 5e-4:
                raise ValueError("draft replay mismatch")
            supported = (e @ net.edges > 0) & m
            stat["menus"] += len(raw)
            stat["supportable"] += int(supported.any(1).sum())
            for tag, logits in [("on", final), ("off", raw)]:
                stat["mass_" + tag] += float((logits.softmax(1) * supported).sum())
            new.extend(
                zip(raw.argmax(1).tolist(), final.argmax(1).tolist(), strict=True)
            )
        if parent is None:
            parent = new
        stat["changed"] = sum(a != b for a, b in new)
        stat["kept_without_graph"] = sum(
            a != b and c == b for (a, b), (c, _) in zip(parent, new, strict=True)
        )
        stat["against_without_graph"] = sum(
            a != b and c == a for (a, b), (c, _) in zip(parent, new, strict=True)
        )
        data[name] = dict(stat)
    return data


def summarize(evidence):
    group = [(s, rows) for s, rows, _ in evidence]
    menus = [r for _, _, rr in evidence for r in rr]
    openings = [s for s, rows in group]
    if openings != SUBSET or not all(rows for _, rows in group):
        raise ValueError("missing menu")
    rows = [r for _, rr in group for r in rr]
    index = np.cumsum([0] + [len(rr) for _, rr in group])
    episodes = {}
    scores = {}
    result = {"draft": draft(menus)}
    for name in POLICIES:
        facts, err = compare(rows, name)
        if name == "pre":
            result["maxerr"] = err
        scores[name] = {
            **{k: float(np.mean([f[k] for f in facts])) for k in KEYS},
            "changed": sum(f["changed"] for f in facts),
            "clear_contested": float(
                np.mean([f["clear"] for f in facts if f["switch"]])
            ),
        }
        episodes[name] = [
            {
                "opening": s,
                **{
                    k: float(np.mean([f[k] for f in facts[index[i] : index[i + 1]]]))
                    for k in KEYS
                },
            }
            for i, s in enumerate(openings)
        ]
    return result | {
        "episodes": len(group),
        "states": len(rows),
        "actions": sum(r["n_classes"] for r in rows),
        "switch": sum(f["switch"] for f in facts),
        "policies": scores,
        "paired_by_run": {
            k + "-" + v: contrast(episodes[k], episodes[v], KEYS)
            for k, v in (
                ("practice", "strict"),
                ("practice", "pre"),
                ("mid", "pre"),
                ("practice", "mid"),
            )
        },
    }


def run():
    torch.set_num_threads(1)
    locks = {k: lock(k) for k in POLICIES}
    with TemporaryDirectory() as folder, ThreadPoolExecutor(4) as pool:
        output = {
            h: summarize(list(pool.map(sample, [(Path(folder), h, s) for s in SUBSET])))
            for h in HEROES
        }
    if any(locks[k]["model"] != identity(p) for k, p in POLICIES.items()):
        raise ValueError("stale")
    REPORT.write_text(encode({"locks": locks, "cells": output}) + "\n")
    for h, r in output.items():
        print(
            h,
            r["episodes"],
            r["states"],
            r["actions"],
            r["switch"],
            r["paired_by_run"]["practice-strict"]["clear"],
        )


if __name__ == "__main__":
    run()
