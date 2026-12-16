"""Paired A10 evaluation. V5 never receives the control's decision or its future."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from metrics import measure
from v2_env import ROLES, batch, load, run, store
from v2_train import digest
from v4_audit import options
from v4_data import TEST, D
from v4_eval import compare, metrics
from v4_signal import summarize
from v4_train import AGENT, actor, fingerprint
from v5_train import restore

ROOT = Path("runs/v5")


def check(d, c, s):
    if (
        (d["role"], d["seed"], d["soft"]) != (c, s, False)
        or d["outcome"] not in {"won", "lost"}
        or len(d["events"]) != len(d["trace"])
    ):
        raise ValueError("Invalid paired simulation")


def control(c, s, stamp, sim):
    key = f"{c}-{s}.gz"
    d = load(D / "paired" / stamp / key)
    if d["agent"] != sim or d["policy"] != stamp:
        raise ValueError("Unknown control")
    check(d, c, s)
    base = d.pop("reference")
    check(base, c, s)
    if any(p["selected"] != p["teacher"] for p in base["path"]):
        raise ValueError("Baseline action mismatch")
    return base, d


def reuse(policy, d):
    """A trajectory can be shared only if every construction decision agrees."""
    past = []
    for orig in d["path"]:
        p = {
            k: v
            for k, v in orig.items()
            if k not in {"saved", "selected", "new", "v", "logprob", "teacher"}
        }
        a = policy(d["role"], p, d["trace"][: p["seen"]], past)
        if a != orig["selected"]:
            return None
        past.append(dict(p, selected=a, teacher=orig["teacher"]))
    return dict(d, path=past)


def collect(count, jobs):
    torch.set_num_threads(1)
    model = restore()
    policy = actor(model)
    stamp = fingerprint(model)
    sim = digest(AGENT)
    ref = json.loads((D / "training.json").read_text())["fingerprint"]

    def one(c, s):
        dest = ROOT / "paired" / stamp / f"{c}-{s}.gz"
        if not dest.exists():
            source = "simulation"
            orig = D / "paired" / ref / f"{c}-{s}.gz"
            d = None
            if orig.exists():
                base, prior = control(c, s, ref, sim)
                for label, trace in [("v4", prior), ("instinct", base)]:
                    d = reuse(policy, trace)
                    if d is not None:
                        source = label
                        break
            if d is None:
                d = run(c, s, policy, observe=True)
            store(dest, dict(d, policy=stamp, agent=sim, replay=source))
        d = load(dest)
        check(d, c, s)
        if (d["policy"], d["agent"]) != (stamp, sim):
            raise ValueError("Unknown V5 policy")
        return c, s, d["outcome"], d["replay"]

    batch(one, [(c, s) for s in TEST[:count] for c in ROLES], jobs)


def compact(d):
    outcome = summarize(d)
    # Pre-existing descriptive rule. Never fed back to an actor.
    highlight = measure(dict(d, char=d["role"]))
    return {
        "observation": outcome,
        "outcome": d["outcome"],
        "deck": range(len(d["deck"])),
        "offers": [(options(p), p["selected"]) for p in d["path"] if p["type"] == 10],
        "removes": sum(
            p["type"] == 14 and p["kinds"][p["selected"]] == 27 for p in d["path"]
        ),
        "highlight": highlight["fun"],
        "tags": highlight["tags"],
        "skip_act": [
            (p["act"], p["kinds"][p["selected"]] == 18)
            for p in d["path"]
            if p["type"] == 10
        ],
        "replay": d.get("replay"),
    }


def summary(rows):
    out = metrics(rows)
    hi = sum(d["highlight"] for d in rows)
    victories = [d for d in rows if d["outcome"] == "won"]
    out.update(
        highlights=hi,
        highlights_per_win=hi / len(victories) if victories else None,
        highlights_per_run=hi / len(rows),
        highlight_categories=dict(Counter(k for d in victories for k in d["tags"])),
        skip_by_act={
            str(i): [sum(a), len(a)]
            for i in range(1, 4)
            if (a := [b for d in rows for act, b in d["skip_act"] if act == i])
        },
        reused=dict(Counter(d["replay"] for d in rows if d["replay"])),
    )
    for k in ("dead", "pace", "repeat", "peak"):
        out["won_means"][k] = (
            mean(d["observation"][k] for d in victories) if victories else None
        )
    return out


def paired(a, b):
    out = compare(a, b)
    z = np.array(
        [
            [
                int(d["highlight"]),
                d["observation"]["win"],
                int(e["highlight"]),
                e["observation"]["win"],
            ]
            for d, e in zip(a, b, strict=True)
        ]
    )
    draws = (
        np.random.default_rng(54706).multinomial(
            len(z), np.full(len(z), 1 / len(z)), size=10000
        )
        @ z
    )
    x, w, y, v = draws.T
    keep = (w > 0) & (v > 0)
    if keep.any():
        out["highlight_per_win_delta95"] = np.quantile(
            y[keep] / v[keep] - x[keep] / w[keep], [0.025, 0.975]
        ).tolist()
    out["highlight_per_run_delta95"] = np.quantile(
        (y - x) / len(z), [0.025, 0.975]
    ).tolist()
    return out


def report(count, control_only=False):
    sim = digest(AGENT)
    ref = json.loads((D / "training.json").read_text())["fingerprint"]
    out = {"agent": sim, "control": ref, "per_role": count}
    if not control_only:
        stamp = fingerprint(restore())
        out["policy"] = stamp
    for c in ROLES:
        rows = {"instinct": [], "v4": []}
        if not control_only:
            rows["v5"] = []
        for s in TEST[:count]:
            a, b = control(c, s, ref, sim)
            rows["instinct"].append(compact(a))
            rows["v4"].append(compact(b))
            if not control_only:
                d = load(ROOT / "paired" / stamp / f"{c}-{s}.gz")
                check(d, c, s)
                if (d["policy"], d["agent"]) != (stamp, sim):
                    raise ValueError("Unexpected policy")
                rows["v5"].append(compact(d))
        out[c] = {k: summary(r) for k, r in rows.items()}
        for k in list(rows)[1:]:
            out[c][k + "_vs_instinct"] = paired(rows["instinct"], rows[k])
        if not control_only:
            out[c]["v5_vs_v4"] = paired(rows["v4"], rows["v5"])
        for k in rows:
            m = out[c][k]
            print(c, k, m["wins"], m["highlights"], m["won_means"], flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    key = "controls" if control_only else "paired"
    (ROOT / f"{key}-{count}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=96)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument(
        "--mode", choices=("collect", "report", "both", "controls"), default="both"
    )
    args = cli.parse_args()
    if not 0 < args.count <= len(TEST):
        cli.error("Invalid panel size")
    if args.mode in ("collect", "both"):
        collect(args.count, args.jobs)
    if args.mode != "collect":
        report(args.count, args.mode == "controls")
