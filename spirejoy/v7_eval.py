"""Paired evaluation on the locked panel, including an independent draft control."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from v2_env import ROLES, batch, load, run, store
from v2_train import digest
from v4_data import TEST, D
from v4_train import AGENT, actor, fingerprint, inputs
from v5_eval import check, compact, paired, reuse, summary
from v6_eval import read as prior_run
from v6_scale import balanced
from v6_train import restore as original
from v7_train import restore

ROOT = Path("runs/v7")
PRIMARY = ("v7", "v7i")
CONTROLS = ("instinct", "v6", "v6r")


def setup():
    torch.set_num_threads(1)
    models = {k: restore(k) for k in (*PRIMARY, "v7base", "v7raw")}
    stamps = {
        "instinct": json.loads((D / "training.json").read_text())["fingerprint"],
        "v6": fingerprint(original()),
        "v6r": fingerprint(balanced()),
        **{k: fingerprint(m) for k, m in models.items()},
    }
    return models, stamps, digest(AGENT)


def read(label, c, s, stamps, sim):
    if label in CONTROLS:
        return prior_run(label, c, s, stamps, sim)
    d = load(ROOT / "paired" / stamps[label] / f"{c}-{s}.gz")
    check(d, c, s)
    if (d["agent"], d["policy"]) != (sim, stamps[label]):
        raise ValueError("Unknown checkpoint")
    return d


def collect(n, jobs, models, stamps, sim, variants):
    policies = {k: actor(m) for k, m in models.items()}

    def one(label, c, s):
        path = ROOT / "paired" / stamps[label] / f"{c}-{s}.gz"
        if not path.exists():
            parent = {
                "v7i": "v6",
                "v7": "v6r",
                "v7base": "v7",
                "v7raw": "v6r",
                "v7i-l2": "v7i",
            }[label]
            orig = read(parent, c, s, stamps, sim)
            d = reuse(policies[label], orig)
            source = parent
            if d is None:
                d = run(c, s, policies[label], observe=True)
                source = "simulation"
            check(d, c, s)
            store(path, dict(d, policy=stamps[label], agent=sim, replay=source))
        d = read(label, c, s, stamps, sim)
        return label, c, d["outcome"], d["replay"]

    batch(one, [(k, c, s) for s in TEST[:n] for c in ROLES for k in variants], jobs)


def sizes(rows):
    a = [len(d["deck"]) for d in rows if d["outcome"] == "won"]
    return {
        "median": median(a) if a else None,
        "at_most_25": sum(n <= 25 for n in a),
        "under_30": sum(n < 30 for n in a),
        "at_least_40": sum(n >= 40 for n in a),
    }


def report(n, stamps, sim, ablate, unit=False):
    labels = (*CONTROLS, *PRIMARY) + (("v7base", "v7raw") if ablate else ())
    if unit:
        labels = ("instinct", "v7i", "v7i-l2")
    out = {
        "models": {k: stamps[k] for k in labels},
        "policy": stamps["v7i-l2" if unit else "v7"],
        "agent": sim,
        "instinct_actor": inputs()["actor"],
        "per_role": n,
    }
    for c in ROLES:
        runs = {}
        out[c] = {}
        for k in labels:
            rows = [compact(read(k, c, s, stamps, sim)) for s in TEST[:n]]
            runs[k] = rows
            r = out[c][k] = dict(summary(rows), won_sizes=sizes(rows))
            print(
                c,
                k,
                r["wins"],
                r["highlights"],
                r["won_means"]["size"],
                r["won_sizes"],
                r["skip"],
                flush=True,
            )
        for a, b in [
            ("instinct", "v7"),
            ("instinct", "v7i"),
            ("v6r", "v7"),
            ("v6", "v7i"),
            ("v7i", "v7"),
            ("v7base", "v7"),
            ("v7i", "v7i-l2"),
            ("v7raw", "v7base"),
        ]:
            if a in runs and b in runs:
                out[c][b + "_vs_" + a] = paired(runs[a], runs[b])
    key = "ablate" if ablate else "paired"
    if unit:
        key = "unit"
    (ROOT / f"{key}-{n}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--mode", choices=("collect", "report", "both"), default="both")
    control = parser.add_mutually_exclusive_group()
    control.add_argument(
        "--unit", action="store_true", help="Compare the L2 fit with V7i"
    )
    control.add_argument(
        "--ablate",
        action="store_true",
        help="Add the no-gain control after the main panel",
    )
    args = parser.parse_args()
    if not 1 <= args.count <= len(TEST):
        parser.error("Invalid evaluation panel")
    models, stamps, sim = setup()
    variants = ("v7base", "v7raw") if args.ablate else PRIMARY
    if args.unit:
        models["v7i-l2"] = restore("v7i-l2")
        stamps["v7i-l2"] = fingerprint(models["v7i-l2"])
        variants = ("v7i-l2",)
    if args.mode != "report":
        collect(
            args.count,
            args.jobs,
            models,
            stamps,
            sim,
            variants,
        )
    if args.mode != "collect":
        report(args.count, stamps, sim, args.ablate, args.unit)
