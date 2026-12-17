"""Replay both towers on a fixed sample of decisions reached by Cover."""

import argparse
import json
from statistics import mean

import numpy as np

from pulse_fit import EVAL
from pulse_schedule import ROOT
from v9_collect import ROLES, collect, digest, read, weights
from v9_data import decode
from video_rules_audit import check_manifest

PROBE = ROOT / "moves"
STARTS = EVAL[:6]


def compare(rows):
    """Quantify export/replay drift separately from differences between arms."""
    if not rows or any(
        not r["sample"]
        or r["n_classes"] < 2
        or r["a"] != np.argmax(r["logits"])
        or len(r["logits"]) != r["n_classes"]
        for r in rows
    ):
        raise ValueError("invalid greedy decision")
    distances = []
    for r in rows:
        a, b = (np.asarray(r[arm + "_p"]) for arm in ("win", "pulse"))
        if any(
            p.shape != (r["n_classes"],)
            or np.any(p < 0)
            or not np.isclose(p.sum(), 1.0)
            or r[key] != np.argmax(p)
            for key, p in (("win", a), ("pulse", b))
        ):
            raise ValueError("invalid replay")
        distances.append(float(np.abs(a - b).sum() / 2))
    return {
        "decisions": len(rows),
        "mean_tv": mean(distances),
        "changed": sum(int(r["win"] != r["pulse"]) for r in rows),
        "replay_drift": sum(int(r["a"] != r["pulse"]) for r in rows),
        "different_on_stable_rows": sum(
            int(r["a"] == r["pulse"] and r["win"] != r["pulse"]) for r in rows
        ),
    }


def report():
    import torch

    from v8_fork_replay import predict
    from v8_model import read_policy

    torch.set_num_threads(1)
    meta = check_manifest(PROBE, "moves", STARTS)
    evaluation = {}
    for arm in ("win", "pulse"):
        m = check_manifest(ROOT / ("eval-" + arm), "eval", EVAL)
        if m[1:] != [digest(w) for w in weights(ROOT / arm)]:
            raise ValueError("inconsistent policy")
        evaluation[arm] = m
    if meta[1:] != evaluation["pulse"][1:]:
        raise ValueError("wrong reference")
    data = {
        "sampled_starts_per_role": len(STARTS),
        "probe_manifest": meta,
        "evaluation": evaluation,
        "roles": {},
    }
    for role in ROLES:
        rows = []
        for s in STARTS:
            f = PROBE / f"{role}-{s}.gz"
            (g,) = read(f)
            if [g] != read(ROOT / "eval-pulse" / f.name):
                raise ValueError("path drift")
            part = [r for r in decode(f.with_suffix(".bin")) if r["sample"]]
            for t, n in enumerate(g["counts"]):
                if sum(r["is_combat"] == t for r in part) != min(128, n):
                    raise ValueError("missing sample")
            rows.extend(r for r in part if r["n_classes"] > 1)
        data["roles"][role] = {}
        for i, tower in enumerate(("build", "combat")):
            part = [r for r in rows if r["is_combat"] == i]
            nets = {
                arm: read_policy(weights(ROOT / arm)[i])[0].eval() for arm in evaluation
            }
            predict(nets, part)
            data["roles"][role][tower] = compare(part)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("probe", "audit"))
    cli.add_argument("--jobs", type=int, default=1)
    a = cli.parse_args()
    if a.mode == "probe":
        collect(PROBE, weights(ROOT / "pulse"), STARTS, "moves", a.jobs)
    else:
        print(json.dumps(report(), indent=2, allow_nan=False))
