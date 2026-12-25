"""Matched two-tower updates. Keep the trust projection on identical natural menus."""

import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g22_fit as optimizer
from g17_towers import group
from g19_fit import slope, update
from g21_collect import BASE, ROOT, TRAIN, actor_files, digest, lock_actor, write
from g22_data import RESULT as ORIGINAL
from g22_reward import ARMS, SCORES, calibrate
from g23_data import RESULT
from g23_data import validate as verify
from g24_batches import COLUMNS, data, ranks
from g24_data import RESULT as NESTED
from g24_data import validate as checked
from g24_sample import OUT

MODELS = {k: "g24_" + k for k in COLUMNS}


def metadata(k):
    folder = ROOT / MODELS[k]
    return {
        "arm": k,
        "objective": ARMS[COLUMNS[k]],
        "inputs": {
            "parent": lock_actor(BASE),
            "control": digest(ORIGINAL),
            "hybrids": digest(RESULT),
            "nested": digest(NESTED),
            "calibration": digest(SCORES),
            "plan": digest(Path("GRAPH24_PLAN.md")),
            "rates": optimizer.RATES,
            "steps": optimizer.STEPS,
        },
        "code": {
            n: digest(Path(n + ".py"))
            for n in (
                "g24_fit",
                "g24_batches",
                "g24_data",
                "g24_sample",
                "g23_batches",
                "g23_sample",
                "g23_data",
                "g22_fit",
                "g22_batches",
                "g22_reward",
                "g22_data",
                "g21_batches",
                "g19_fit",
                "g15_fit",
                "g15_model",
                "kg_fit",
                "loom_net",
                "g8_data",
                "g17_data",
                "g17_fit",
            )
        },
        "actors": [digest(p) for p in actor_files(folder)],
        "state": digest(folder / "joint.pt"),
        "config": digest(folder / "relation.json"),
    }


def validate(k):
    folder = ROOT / MODELS[k]
    m = metadata(k)
    report = json.loads(Path(f"results/graph24-{k}.json").read_text())
    if (
        m != json.loads((folder / "summary.json").read_text())
        or report["meta"] != m
        or len(report["steps"]) != optimizer.STEPS + 1
        or m["config"] != digest(ROOT / BASE / "relation.json")
    ):
        raise ValueError("different model or experiment")
    return json.loads((folder / "relation.json").read_text())


def save(k, net, state, info):
    import torch

    folder = ROOT / MODELS[k]
    folder.mkdir(exist_ok=True)
    changed = Counter(
        group(n)
        for n, x in net.state_dict().items()
        if not torch.equal(x, state["model"][n])
    )
    if set(changed) != {"build", "combat"}:
        raise ValueError(("wrong towers", changed))
    for i, f in enumerate(actor_files(folder)):
        net.export(f, i == 1, MODELS[k], draft=i == 2)
    torch.save({**state, "model": net.state_dict()}, folder / "joint.pt")
    write(
        folder / "relation.json",
        json.loads((ROOT / BASE / "relation.json").read_text()),
    )
    m = metadata(k)
    write(Path(f"results/graph24-{k}.json"), {"meta": m, "changes": changed, **info})
    write(folder / "summary.json", m)


def fit(k, small=False):
    """Each invocation is serial in its own process. Keep archived optimizer code byte-identical."""
    suffix = OUT / k
    suffix.mkdir(parents=True, exist_ok=True)
    if not small:
        verify()
        checked()
    col = ARMS[COLUMNS[k]]

    def load(net, name, smoke):
        if name != col:
            raise ValueError("unexpected reward")
        return data(net, k, smoke)

    def export(name, net, state, info):
        if small or name != col:
            raise ValueError("unexpected export")
        save(k, net, state, info)

    def panel(fork):
        return [b for b in fork if not b.get("nested24")]

    def project(net, opt, params, scale, evaluate, fork, limit):
        return update(net, opt, params, scale, evaluate, panel(fork), limit)

    with patch.multiple(
        optimizer,
        data=load,
        save=export,
        OUT=suffix,
        ranks=ranks,
        update=project,
        slope=lambda net, fork: slope(net, panel(fork)),
    ):
        optimizer.fit(col, TRAIN[:3] if small else None)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    calibrate()
    for k in sys.argv[1:] or list(MODELS):
        if k == "smoke":
            for t in MODELS:
                fit(t, True)
            continue
        if not (ROOT / MODELS[k] / "summary.json").exists():
            fit(k)
        validate(k)
