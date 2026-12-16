"""Probe warm-start and entity representation effects under independent drafting."""

import argparse
import json

import torch

from v2_env import ROLES
from v2_train import digest
from v4_data import TEST
from v4_train import AGENT, fingerprint
from v5_audit import telemetry
from v5_eval import compact, paired, summary
from v6_audit import follow
from v6_eval import ROOT, collect, read
from v6_train import restore


def evaluate(count, jobs):
    torch.set_num_threads(1)
    controls = ("cold", "fresh_id")
    models = {"v6": restore(), **{k: restore(k) for k in controls}}
    stamps = {k: fingerprint(m) for k, m in models.items()}
    sim = digest(AGENT)
    collect(count, jobs, models, stamps, sim, controls)
    out = {"agent": sim, "models": stamps, "per_role": count}
    for c in ROLES:
        data = {}
        out[c] = {}
        for label in models:

            def runs(c=c, label=label):
                return (read(label, c, s, stamps, sim) for s in TEST[:count])

            data[label] = [compact(d) for d in runs()]
            row = summary(data[label])
            row.update(telemetry(c, runs()))
            if c == "Silent":
                row["first_planner"] = follow(runs())
            out[c][label] = row
            print(c, label, row["wins"], row["highlights"], row["skip"], flush=True)
        for k in controls:
            out[c][k + "_vs_v6"] = paired(data["v6"], data[k])
    (ROOT / f"controls-{count}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=96)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if not 0 < args.count <= len(TEST):
        cli.error("Invalid panel size")
    evaluate(args.count, args.jobs)
