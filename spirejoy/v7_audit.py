"""Frozen-policy evidence. Names, diagnostic splits and panel data live only here."""

import argparse
import json
from collections import Counter, defaultdict

import torch

from metrics import measure
from v2_env import ROLES, load
from v4_audit import options
from v4_data import TEST
from v4_explore import validate
from v4_train import sample
from v5_audit import WATCH, supply, telemetry
from v5_late import eligible
from v6_audit import follow, outcome_pairs
from v6_eval import ROOT as PREVIOUS
from v6_train import restore as original
from v7_eval import PRIMARY, ROOT, read, setup


def choices(model, item, unscaled):
    score, _, _, prior, _, own, gain, _ = model.parts(item)
    raw = unscaled(item)[0]
    values = {
        "v6": raw,
        "v6norm": own,
        "v7raw": raw + prior,
        "v7i": own + gain,
        "v7base": own + prior,
        "v7": score,
    }
    return {label: int(z.argmax()) for label, z in values.items()}


def matched(c, model, stamps, sim):
    unscaled = original()
    counts = defaultdict(lambda: defaultdict(Counter))
    flips = Counter()
    for i, s in enumerate(TEST):
        d = read("instinct", c, s, stamps, sim)
        for j, p in enumerate(d["path"]):
            if p["type"] != 10 or 17 not in p["kinds"]:
                continue
            labels = options(p)
            names = set(WATCH[c]) & set(labels)
            if not names and i >= 96:
                continue
            best = choices(model, sample(d, j), unscaled)
            best["instinct"] = p["selected"]
            if i < 96 and len(labels) >= 2:
                flips["screens"] += 1
                for old, new in [
                    ("v6", "v7i"),
                    ("v6", "v6norm"),
                    ("v6norm", "v7i"),
                    ("v7raw", "v7base"),
                    ("v7base", "v7"),
                    ("v7i", "v7"),
                    ("instinct", "v7"),
                    ("instinct", "v7i"),
                ]:
                    row = f"{old}_to_{new}"
                    a, b = best[old], best[new]
                    flips[row] += int(a != b)
                    flips[row + "_new_skip"] += int(a != b and p["kinds"][b] == 18)
                    flips[row + "_lost_skip"] += int(a != b and p["kinds"][a] == 18)
            for name in names:
                groups = ["all"]
                draw, discard, *_ = supply(p)
                if name == "MASTER_PLANNER":
                    groups.append("discard_high" if discard >= 0.10 else "discard_low")
                if name == "BLOODLETTING":
                    groups.append("draw_high" if draw >= 0.15 else "draw_low")
                for group in groups:
                    r = counts[name][group]
                    r["offers"] += 1
                    for k, a in best.items():
                        r[k] += int(labels[a] == name)
    return {"changes": flips, "cards": dict(sorted(counts.items()))}


def late(c, model, stamps, sim):
    """Fixed, previously simulated test forks. The continuation does not change."""
    unscaled = original()
    result = defaultdict(Counter)
    for s in TEST[:96]:
        src = read("v6r", c, s, stamps, sim)
        j = next((j for j, p in enumerate(src["path"]) if eligible(p)), None)
        if j is None:
            continue
        d = load(PREVIOUS / "late" / stamps["v6r"] / f"{c}-{s}.gz")
        if (d["role"], d["seed"], d["agent"], d["policy"]) != (
            c,
            s,
            sim,
            stamps["v6r"],
        ) or d["trace"] != src["trace"]:
            raise ValueError("Unexpected late continuation")
        arms = validate(dict(d, producer=d["policy"]), d["policy"], j)
        p = d["path"][j]
        wins = {e["path"][j]["selected"]: e["outcome"] == "won" for e in arms}
        high = {
            e["path"][j]["selected"]: measure(
                dict(e, char=c, trace=e["trace"][p["seen"] :])
            )["fun"]
            for e in arms
        }
        skip = p["kinds"].index(18)
        best = choices(model, sample(d, j), unscaled)
        best.update(v6r=p["selected"], instinct=p["teacher"])
        for k, a in best.items():
            r = result[k]
            r["menus"] += 1
            r["all_win"] += int(all(wins.values()))
            r["all_win_take"] += int(all(wins.values()) and a != skip)
            r["won"] += int(wins[a])
            r["take"] += int(a != skip)
            r["take_win_skip_loss"] += int(wins[a] and not wins[skip])
            r["take_loss_skip_win"] += int(wins[skip] and not wins[a])
            if a != skip and wins[a] and wins[skip]:
                r["both_win"] += 1
                r["only_take_highlight"] += int(high[a] and not high[skip])
                r["only_skip_highlight"] += int(high[skip] and not high[a])
    return dict(result)


def natural(c, k, stamps, sim):
    outcomes = []

    def group():
        for s in TEST:
            yield read(k, c, s, stamps, sim)

    def tracked():
        for d in group():
            outcomes.append(
                (d["seed"], d["outcome"] == "won", measure(dict(d, char=c))["fun"])
            )
            yield d

    out = telemetry(c, tracked())
    if c == "Silent":
        out["first_planner"] = follow(group())
    return out, outcomes


@torch.inference_mode()
def run(mode):
    models, stamps, sim = setup()
    model = models["v7"]
    out = {"models": stamps, "agent": sim, "per_role": len(TEST)}
    for c in ROLES:
        if mode == "fixed":
            out[c] = dict(
                matched(c, model, stamps, sim), late=late(c, model, stamps, sim)
            )
            print(c, out[c]["changes"], out[c]["late"]["v7"], flush=True)
        else:
            out[c] = {}
            results = {}
            for k in ("instinct", "v6", "v6r", *PRIMARY):
                out[c][k], results[k] = natural(c, k, stamps, sim)
                print(c, k, out[c][k]["contexts"], flush=True)
            out[c]["paired_highlights"] = {
                k: outcome_pairs(results["instinct"], results[k]) for k in PRIMARY
            }
    (ROOT / f"{mode}-{len(TEST)}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fixed", "natural"))
    run(cli.parse_args().mode)
