"""Post-hoc probes only. No annotations or human frequencies. Never imported for training."""

import argparse
import json
from collections import Counter, defaultdict
from statistics import mean

import numpy as np
import torch

from v2_env import ROLES, load
from v2_signal import V, clean, opt
from v2_train import digest
from v4_audit import labels, options
from v4_data import TEST
from v4_net import tags
from v4_signal import TARGETS
from v4_train import AGENT, fingerprint, sample
from v4_train import restore as load_control
from v5_eval import ROOT, check, control
from v5_train import restore

WATCH = {
    "Silent": (
        "MASTER_PLANNER",
        "CORROSIVE_WAVE",
        "GRAND_FINALE",
        "ADRENALINE",
        "ENVENOM_CARD",
    ),
    "Ironclad": ("THRASH", "JUGGLING_CARD", "STOKE", "BLOODLETTING"),
}


def supply(p):
    table, ids = tags()
    deck = [ids.get(clean(k), 0) for k, _ in p["deck"]]
    return table[deck].sum(0) / max(1, len(deck))


def conditions(p):
    """Fixed bins for descriptive comparisons only, with denominators."""
    draw, discard, *_ = supply(p)
    flags = tags()[0]
    items = options(p)
    idx = [j for j, k in enumerate(p["kinds"]) if k == 17]
    fuel = [j for j in idx if flags[opt(p, j), 4]]
    if fuel:
        yield (
            "energy_by_draw",
            "at_least_15pct" if draw >= 0.15 else "below_15pct",
            fuel,
        )
    if "MASTER_PLANNER" in items:
        yield (
            "planner_by_discard",
            "at_least_10pct" if discard >= 0.1 else "below_10pct",
            [items.index("MASTER_PLANNER")],
        )
    for name in ("CORROSIVE_WAVE", "ENVENOM_CARD"):
        if name in items:
            present = any(
                t[1] == 8 and V[t[2]][1] == "SNECKO_SKULL" for t in p["tokens"]
            )
            yield (
                name + "_by_skull",
                "present" if present else "absent",
                [items.index(name)],
            )


def margin(scores, idx):
    return float(
        scores[idx].max()
        - scores[[i for i in range(len(scores)) if i not in idx]].max()
    )


@torch.inference_mode()
def policy_audit(models, base_runs):
    groups = defaultdict(lambda: defaultdict(list))
    totals = defaultdict(Counter)
    errors = defaultdict(list)
    for d in base_runs:
        game = defaultdict(list)
        for j, z in labels(d):
            p = d["path"][j]
            if len(p["kinds"]) < 2 or 17 not in p["kinds"]:
                continue
            x = sample(d, j)
            a = p["selected"]
            tests = list(conditions(p))
            for m, model in models.items():
                s, _, _, ref, ev = model(x)
                if int(ref.argmax()) != a:
                    raise ValueError("Control ranking mismatch")
                game[m].append(np.square(ev[a].sigmoid().numpy() - z))
                pred = int(s.argmax())
                r = totals[m]
                r["screens"] += 1
                r["changes"] += int(pred != a)
                r["changed_to_skip"] += int(pred != a and p["kinds"][pred] == 18)
                r["card_to_card"] += int(
                    pred != a and p["kinds"][pred] == p["kinds"][a] == 17
                )
                muted = x[0].clone()
                muted[:, -64:] = 0
                r["product_flips"] += int(
                    int(model((muted, *x[1:]))[0].argmax()) != pred
                )
                for name, level, idx in tests:
                    if len(idx) == len(s):
                        continue
                    key = name + "/" + level
                    groups[key][m].append(
                        (
                            int(pred in idx),
                            margin(s, idx),
                            margin(s, idx) - margin(ref, idx),
                        )
                    )
                    if m == "v4":
                        groups[key]["instinct"].append(
                            (int(a in idx), margin(ref, idx), 0.0)
                        )
        for m, rows in game.items():
            errors[m].append(np.mean(rows, axis=0))
    return {
        "changes": dict(totals),
        "mse_fixed_instinct_future": {
            m: dict(zip(TARGETS, np.mean(rows, axis=0).tolist(), strict=True))
            for m, rows in errors.items()
        },
        "contexts": {
            key: {
                m: {
                    "picks": sum(r[0] for r in rows),
                    "offers": len(rows),
                    "mean_margin": mean(r[1] for r in rows),
                    "mean_change": mean(r[2] for r in rows),
                }
                for m, rows in series.items()
            }
            for key, series in groups.items()
        },
    }


def telemetry(c, runs):
    by_card = {name: Counter() for name in WATCH[c]}
    strat = defaultdict(Counter)
    for d in runs:
        for p in d["path"]:
            if p["type"] != 10:
                continue
            opts = options(p)
            a = p["selected"]
            for name, level, idx in conditions(p):
                entry = strat[name + "/" + level]
                entry["offers"] += 1
                entry["picks"] += int(a in idx)
            for name in by_card.keys() & set(opts):
                k = by_card[name]
                k["offers"] += 1
                k["picks"] += int(opts[a] == name)
                if opts[a] != name:
                    continue
                k["wins"] += int(d["outcome"] == "won")
                k["early"] += int(p["act"] == 1)
                rows = d["trace"][p["seen"] :]
                plays = [
                    r
                    for r in rows
                    if r[6] == "play" and r[4] and clean(r[4]) == clean(name)
                ]
                k["played_later"] += int(bool(plays))
                k["played_two_fights"] += int(len({r[0] for r in plays}) >= 2)
                k["later_boss_play"] += int(any(r[1] == "boss" for r in plays))
    return {"followup": by_card, "contexts": dict(strat)}


@torch.inference_mode()
def audit(n, probe, control_only):
    torch.set_num_threads(1)
    models = {"v4": load_control()}
    if not control_only:
        models["v5"] = restore()
    ids = {k: fingerprint(m) for k, m in models.items()}
    sim = digest(AGENT)
    out = {"per_role": n, "fixed_per_role": probe, "models": ids}
    for c in ROLES:

        def group(label, c=c):
            for s in TEST[:n]:
                if label == "v5":
                    d = load(ROOT / "paired" / ids["v5"] / f"{c}-{s}.gz")
                    if d["agent"] != sim or d["policy"] != ids["v5"]:
                        raise ValueError("Wrong agent")
                    check(d, c, s)
                    yield d
                else:
                    yield control(c, s, ids["v4"], sim)[int(label == "v4")]

        pool = (control(c, s, ids["v4"], sim)[0] for s in TEST[:probe])
        out[c] = {"fixed": policy_audit(models, pool)}
        print(c, out[c]["fixed"]["changes"], flush=True)
        for label in ("instinct", *models):
            out[c][label] = telemetry(c, group(label))
            print(label, out[c][label]["followup"], flush=True)
    key = "control" if control_only else "audit"
    (ROOT / f"{key}-{n}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=96)
    cli.add_argument("--probe", type=int, default=96)
    cli.add_argument("--controls", action="store_true")
    args = cli.parse_args()
    if not 0 < args.probe <= args.count <= len(TEST):
        cli.error("Panel size mismatch")
    audit(args.count, args.probe, args.controls)
