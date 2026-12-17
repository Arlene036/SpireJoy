"""Next on-policy PPO update, including the combat policy that collected the runs.

binary and relay use identical fresh observations and the same pure-win parent.
continued is a separate on-policy check from a rule-trained parent. Never use it
to estimate the effect of changing only the second objective.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from axis_rollout import OPENINGS
from axis_rollout import ROOT as DATA
from loom_fit import LIMIT, RATE, STEPS, objective
from relay_cache import ROOT, model_for, paths, wait_for
from relay_data import stream
from soft_fit import actor_files
from span_fit import validate as reference
from v9_collect import ROLES, digest

ARMS = {"relay": ("binary", 1), "binary": ("binary", 0), "continued": ("span", 1)}
FIT = ROOT / "trained"


def config(label):
    source, col = ARMS[label]
    previous = reference(source)
    c = previous["config"]
    c["parent"] = previous["checkpoint"]
    c["source"] = source
    c["objective_column"] = col
    c["ranking"] = 0
    c["rates"] = RATE
    c["steps"] = STEPS
    for k in ("relay_fit", "relay_data", "relay_cache", "axis_rollout"):
        c["sources"][k] = digest(Path(k + ".py"))
    return c


def validate(label):
    folder = FIT / label
    d = json.loads((folder / "summary.json").read_text())
    if (
        d["label"] != label
        or d["config"] != config(label)
        or d["actors"] != list(map(digest, actor_files(folder)))
        or d["checkpoint"] != digest(folder / "joint.pt")
        or d["final"] != d["path"][-1]
        or len(d["path"]) != STEPS + 1
        or not all(v > 0 for v in d["delta"].values())
        or not all(0 <= x <= 0.003 for x in d["training"]["errors"])
        or any(d["training"]["roles"][k]["games"] != len(OPENINGS) for k in ROLES)
        or any(
            t["ranking"] != 0
            or not all(-1e-6 <= t[k][1] <= limit for k, limit in LIMIT.items())
            for t in d["path"]
        )
    ):
        raise ValueError("inconsistent training manifest")
    return d


def fit(label, rows, stats):
    import torch

    from loom_net import groups

    source, column = ARMS[label]
    folder = FIT / label
    if (folder / "summary.json").exists():
        if validate(label)["training"] != stats:
            raise ValueError("sample mismatch")
        return
    model = model_for(source)
    groups_by_name = groups(model)
    original = {k: [p.detach().clone() for p in ps] for k, ps in groups_by_name.items()}
    opt = torch.optim.Adam(
        [{"params": params, "lr": RATE[k]} for k, params in groups_by_name.items()]
    )
    history = []
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        result = objective(model, rows, column, j < STEPS)
        print(label, j, result, flush=True)
        if result["ranking"] != 0 or not all(
            -1e-6 <= result[k][1] <= limit for k, limit in LIMIT.items()
        ):
            raise ValueError("KL boundary or unexpected ranking term")
        history.append(result)
        if j < STEPS:
            opt.step()
    delta = {
        k: max(
            float((p.detach() - q).abs().max())
            for p, q in zip(ps, original[k], strict=True)
        )
        for k, ps in groups_by_name.items()
    }
    if not all(v > 0 for v in delta.values()):
        raise ValueError("unchanged route")
    folder.mkdir(parents=True, exist_ok=True)
    b, c, d = actor_files(folder)
    model.export(b, False, label)
    model.export(c, True, label)
    model.export(d, False, label, draft=True)
    torch.save({"model": model.state_dict()}, folder / "joint.pt")
    result = {
        "label": label,
        "config": config(label),
        "training": stats,
        "delta": delta,
        "path": history,
        "final": history[-1],
        "actors": list(map(digest, (b, c, d))),
        "checkpoint": digest(folder / "joint.pt"),
    }
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(folder / "summary.json")
    validate(label)
    print("saved", label, flush=True)


def train(source, timeout):
    from loom_batches import check

    wait_for(DATA / ("next-" + source + ".json"), timeout)
    wait_for(paths(source, ROLES[-1], OPENINGS[-1])[1], timeout)
    with TemporaryDirectory(dir=ROOT) as folder:
        rows, stats = stream(source, Path(folder))
        print(source, stats["roles"], flush=True)
        stats["errors"] = check(model_for(source), rows)
        print("verified", stats["errors"], flush=True)
        for label, (k, _) in ARMS.items():
            if k == source:
                fit(label, rows, stats)


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser()
    cli.add_argument("source", choices=["binary", "span"])
    cli.add_argument("--timeout", type=int, default=0)
    args = cli.parse_args()
    torch.set_num_threads(3)
    train(args.source, args.timeout)
