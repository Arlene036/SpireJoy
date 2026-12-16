"""Paired A10 evaluation and crossed training / inference ablations."""

import argparse
import json
from pathlib import Path

import torch

from v2_env import ROLES, batch, load, run, store
from v2_train import digest
from v4_data import TEST, D
from v4_train import AGENT, actor, fingerprint
from v5_eval import check, compact, control, paired, summary
from v5_train import restore as residual
from v6_model import with_prior
from v6_scale import balanced
from v6_train import restore

ROOT = Path("runs/v6")
CROSS = ("v5_off", "v6_on")


def policies(cross=False):
    models = {"v5": residual(), "v6": restore(), "v6r": balanced()}
    if cross:
        models.update(
            v5_off=with_prior(models["v5"], False), v6_on=with_prior(models["v6"], True)
        )
    return models


def file_for(label, stamp, c, s):
    root = Path("runs/v5") if label == "v5" else ROOT
    return root / "paired" / stamp / f"{c}-{s}.gz"


def read(label, c, s, stamps, sim):
    if label == "instinct":
        return control(c, s, stamps[label], sim)[0]
    stamp = stamps[label]
    d = load(file_for(label, stamp, c, s))
    check(d, c, s)
    if d["agent"] != sim or d["policy"] != stamp:
        raise ValueError("Policy or binary mismatch")
    return d


def collect(count, jobs, models, stamps, sim, variants):
    choose = {k: actor(v) for k, v in models.items()}

    def one(label, c, s):
        stamp = stamps[label]
        dest = file_for(label, stamp, c, s)
        if not dest.exists():
            d = run(c, s, choose[label], observe=True)
            check(d, c, s)
            store(dest, dict(d, policy=stamp, agent=sim))
        record = read(label, c, s, stamps, sim)
        return label, c, s, record["outcome"]

    batch(
        one,
        [(label, c, s) for s in TEST[:count] for c in ROLES for label in variants],
        jobs,
    )


def report(count, stamps, sim, cross):
    out = {"policy": stamps["v6r"], "models": stamps, "agent": sim, "per_role": count}
    for c in ROLES:
        rows = {}
        for label in stamps:
            rows[label] = [
                compact(read(label, c, s, stamps, sim)) for s in TEST[:count]
            ]
        out[c] = {k: summary(v) for k, v in rows.items()}
        for k in rows:
            m = out[c][k]
            print(
                c, k, m["wins"], m["highlights"], m["skip"], m["won_means"], flush=True
            )
        pairs = [
            ("instinct", "v6"),
            ("v5", "v6"),
            ("instinct", "v6r"),
            ("v5", "v6r"),
            ("v6", "v6r"),
        ]
        if cross:
            pairs.extend(
                [("v5", "v5_off"), ("v6_on", "v6"), ("v5_off", "v6"), ("v5", "v6_on")]
            )
        for a, b in pairs:
            out[c][b + "_vs_" + a] = paired(rows[a], rows[b])
    key = "cross" if cross else "paired"
    (ROOT / f"{key}-{count}.json").write_text(json.dumps(out, indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=96)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument(
        "--cross",
        action="store_true",
        help="Collect both swapped controls after the main panel",
    )
    cli.add_argument("--mode", choices=("collect", "report", "both"), default="both")
    args = cli.parse_args()
    if not 0 < args.count <= len(TEST):
        cli.error("Invalid panel size")
    torch.set_num_threads(1)
    models = policies(args.cross)
    ref = json.loads((D / "training.json").read_text())["fingerprint"]
    stamps = {"instinct": ref, **{k: fingerprint(m) for k, m in models.items()}}
    sim = digest(AGENT)
    if args.mode != "report":
        collect(
            args.count,
            args.jobs,
            models,
            stamps,
            sim,
            CROSS if args.cross else ("v6", "v6r"),
        )
    if args.mode != "collect":
        report(args.count, stamps, sim, args.cross)


if __name__ == "__main__":
    main()
