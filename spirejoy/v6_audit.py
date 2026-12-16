"""Evaluate fixed-state sensitivity and realized play after the models are frozen."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import torch

from metrics import measure
from v2_env import ROLES
from v2_signal import opt
from v2_train import digest
from v4_audit import labels, options
from v4_data import TEST, D
from v4_net import tags
from v4_signal import TARGETS
from v4_train import AGENT, fingerprint, sample
from v5_audit import supply, telemetry
from v5_fork_probe import realization
from v6_eval import ROOT, policies, read


@torch.inference_mode()
def fixed(models, runs):
    counts = defaultdict(Counter)
    differences = Counter()
    errors = defaultdict(list)
    for d in runs:
        game = defaultdict(list)
        for j, z in labels(d):
            p = d["path"][j]
            if len(p["kinds"]) < 2 or 17 not in p["kinds"]:
                continue
            x = sample(d, j)
            a = p["selected"]
            pred = {}
            for k, model in models.items():
                score, _, _, _, events = model(x)
                game[k].append(np.square(events[a].sigmoid().numpy() - z))
                b = int(score.argmax())
                pred[k] = b
                r = counts[k]
                r["screens"] += 1
                r["changes"] += int(a != b)
                r["skipped"] += int(p["kinds"][b] == 18)
                r["card_to_card"] += int(
                    a != b and p["kinds"][a] == p["kinds"][b] == 17
                )
                if k in ("v5", "v6", "v6r"):
                    for feature, sl in [
                        ("products", slice(-64, None)),
                        ("id", slice(0, 256)),
                    ]:
                        muted = x[0].clone()
                        muted[:, sl] = 0
                        r[feature + "_flips"] += int(
                            int(model((muted, *x[1:]))[0].argmax()) != b
                        )
            for left, right in [
                ("v5", "v5_off"),
                ("v6_on", "v6"),
                ("v5_off", "v6"),
                ("v5", "v6_on"),
            ]:
                differences[left + "_to_" + right] += int(pred[left] != pred[right])
        for k, rows in game.items():
            errors[k].append(np.mean(rows, axis=0))
    return {
        "changes": dict(counts),
        "flips": differences,
        "event_mse": {
            k: dict(zip(TARGETS, np.mean(rows, axis=0).tolist(), strict=True))
            for k, rows in errors.items()
        },
    }


def follow(runs):
    """One record per run, starting at the first acquisition via card reward."""
    rows = defaultdict(Counter)
    for d in runs:
        for j, p in enumerate(d["path"]):
            if p["type"] != 10 or options(p)[p["selected"]] != "MASTER_PLANNER":
                continue
            r = rows["at_least_10pct" if supply(p)[1] >= 0.1 else "below_10pct"]
            observed = realization(d, p["seen"], "MASTER_PLANNER")
            r.update(observed)
            for q in d["path"][j + 1 :]:
                if q["type"] != 10:
                    continue
                idx = [
                    i
                    for i, k in enumerate(q["kinds"])
                    if k == 17 and tags()[0][opt(q, i), 1]
                ]
                r["later_discard_offers"] += int(bool(idx))
                r["later_discard_picks"] += int(q["selected"] in idx)
            r["wins_with_link_after_play"] += int(
                d["outcome"] == "won" and observed["arms_with_link_after_play"]
            )
            break
    return dict(rows)


def outcome_pairs(ref, candidate):
    """Keep survivor composition separate from changes on common winning starts."""
    counts = Counter()
    for baseline, policy in zip(ref, candidate, strict=True):
        if baseline[0] != policy[0]:
            raise ValueError("Unpaired starting states")
        _, a, x = baseline
        _, b, y = policy
        if (x and not a) or (y and not b):
            raise ValueError("Highlight requires a win")
        counts["starts"] += 1
        if a and b:
            counts["both_won"] += 1
            counts["both_highlight"] += int(x and y)
            counts["new_highlight"] += int(y and not x)
            counts["lost_highlight"] += int(x and not y)
        elif a or b:
            counts["unique_new_wins"] += int(b)
            counts["unique_base_wins"] += int(a)
            counts["unique_new_highlights"] += int(y)
            counts["unique_base_highlights"] += int(x)
    return dict(counts)


def audit(n, probe):
    torch.set_num_threads(1)
    models = policies(True)
    stamps = {
        "instinct": json.loads((D / "training.json").read_text())["fingerprint"],
        **{k: fingerprint(m) for k, m in models.items()},
    }
    sim = digest(AGENT)
    out = {"models": stamps, "per_role": n, "fixed_per_role": probe}
    for c in ROLES:
        pool = (read("instinct", c, s, stamps, sim) for s in TEST[:probe])
        out[c] = {"fixed": fixed(models, pool)}
        print(c, out[c]["fixed"], flush=True)
        outcomes = defaultdict(list)
        for k in ("instinct", "v5", "v6", "v6r"):

            def group(k=k, c=c):
                for s in TEST[:n]:
                    yield read(k, c, s, stamps, sim)

            def tracked(group=group, c=c, k=k, outcomes=outcomes):
                for d in group():
                    outcomes[k].append(
                        (
                            d["seed"],
                            d["outcome"] == "won",
                            measure(dict(d, char=c))["fun"],
                        )
                    )
                    yield d

            out[c][k] = telemetry(c, tracked())
            if c == "Silent":
                out[c][k]["first_planner"] = follow(group())
            print(c, k, out[c][k]["contexts"], flush=True)
        out[c]["paired_highlights"] = {
            k: outcome_pairs(outcomes["instinct"], outcomes[k])
            for k in ("v5", "v6", "v6r")
        }
    (ROOT / f"audit-{n}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=1000)
    cli.add_argument("--probe", type=int, default=96)
    args = cli.parse_args()
    if not 0 < args.probe <= args.count <= len(TEST):
        cli.error("Panel size mismatch")
    audit(args.count, args.probe)
