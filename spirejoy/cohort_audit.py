"""Evaluation only. Fixed Pulse thresholds and held continuations never enter the fit."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

import horizon_choices
import tandem_alignment
import tandem_probe
import wake_checks
import wake_rewards
from canopy_trial import DEV
from cohort_fit import actors
from cohort_rewards import ROOT
from joyrm.cohort import CohortRewardModel
from joyrm.wake import thin
from junction_data import write
from pulse_reward import Pulse
from v9_collect import ROLES, collect, digest
from wake_observe import BINARY
from weave_checks import context

CROSS = tuple(DEV)[:32]
SWAPS = ("build", "combat")
VARIANTS = ("binary", "cohort", "no_growth", "no_gap", "penalize_weak")


def reserve():
    judge = CohortRewardModel()
    pulses = {h: Pulse(h) for h in ROLES}
    rows = defaultdict(list)
    for k, g in wake_rewards.held():
        r = judge.evaluate(g)
        p = pulses[k[0].split("-")[0]]
        x = dict.fromkeys(VARIANTS, 0.0)
        if g["won"]:
            x["binary"] = 1
            x["cohort"] = r["reward"]
            x["no_growth"] = 0.10 + 0.90 * (r["joy"] - r["growth_bonus"]) ** 2
            x["no_gap"] = 0.10 + 0.90 * (r["joy"] + r["gap_cost"]) ** 2
            x["penalize_weak"] = (
                0.10
                + 0.90
                * (r["joy"] + r["gap_cost"] - 0.08 * r["realized"] * r["observed_gap"])
                ** 2
            )
        rows[k].append(
            dict(
                win=g["won"],
                high=g["won"] and p.target(thin(g)) >= p.reference["cut"],
                **x,
            )
        )
    if (
        len(rows) != 160
        or sum(map(len, rows.values())) != 784
        or any(len(v) not in (4, 12) for v in rows.values())
    ):
        raise ValueError("missing held replays")
    same = {(*k, a): v[a::4] for k, v in rows.items() if len(v) == 12 for a in range(4)}
    if len(same) != 72 or any(len(v) != 3 for v in same.values()):
        raise ValueError("missing held triplets")
    report = {}
    for mode, group in [("choices", rows), ("siblings", same)]:
        report[mode] = {
            h: tandem_alignment.describe(
                {
                    k: v
                    for k, v in group.items()
                    if h == "overall" or k[0].startswith(h + "-")
                },
                VARIANTS,
                "cohort",
            )
            for h in (*ROLES, "overall")
        }
        print(mode, report[mode]["overall"], flush=True)
    write(ROOT / "alignment.json", report)


def weights(key):
    return (
        actors("cohort" if key == "rules" else "binary")
        if key in ("rules", "binary")
        else wake_checks.weights(key)
    )


def against_skip(logits, keys):
    """A higher marginal probability need not imply a better gap to skip."""
    z = np.asarray(logits, dtype=float).reshape(len(keys), 2, 4)
    margins = defaultdict(list)
    for choices, (key, _, _, j) in zip(z, keys, strict=True):
        if j not in (0, 1, 2):
            raise ValueError("not a card")
        margins[key].append(choices[:, j] - choices[:, 3])
    result = {}
    for k, v in margins.items():
        a = np.asarray(v)
        result[k] = {
            "higher_vs_skip": int((a[:, 1] > a[:, 0]).sum()),
            "pairs": len(a),
            "mean": a.mean(0).tolist(),
        }
    return result


def skip_panel():
    import torch

    from relay_context import sample
    from replica_probe import scores
    from v8_model import read_policy

    torch.set_num_threads(1)
    rows, keys, _ = sample()
    if any(list(r["cls_kind"]) != [17, 17, 17, 18] for r in rows):
        raise ValueError("unknown skip slot")
    metrics = {}
    for k in ("rules", "binary"):
        actor = weights(k)[-1]
        metrics[k] = {
            "actor": digest(actor),
            "observed": against_skip(scores(read_policy(actor)[0].eval(), rows), keys),
        }
    write(ROOT / "skip.json", metrics)


def menus():
    names = {
        "rules": "Cohort",
        "binary": "纯胜负",
        "instinct": "原版 Instinct",
        "parent": "训练起点",
    }
    horizon_choices.generate(
        root=ROOT, policies=lambda: {k: weights(k)[-1] for k in names}, labels=names
    )
    write(
        ROOT / "context.json",
        {k: context(k, get_weights=weights) for k in ("rules", "binary")},
    )
    skip_panel()
    tandem_probe.main(ROOT, weights)


def check(label):
    if label not in SWAPS:
        raise ValueError("invalid swap")
    folder = ROOT / ("cross-" + label)
    if json.loads((folder / "config.json").read_text()) != [
        "trace-eval",
        *map(digest, [BINARY, *actors(label)]),
        list(CROSS),
    ] or {p.stem for p in folder.glob("*.gz")} != {
        f"{h}-{s}" for h in ROLES for s in CROSS
    }:
        raise ValueError("unmatched swap panel")
    return folder


def switches(jobs):
    for label in SWAPS:
        policy = actors(label)
        collect(
            ROOT / ("cross-" + label),
            policy[:2],
            CROSS,
            "trace-eval",
            jobs,
            actor=BINARY,
            draft=policy[2],
        )
        print(check(label), flush=True)


def diagnose_previous():
    """Locate the interaction from the prior frozen, matched card interventions."""
    from braid_forks import ROOT as prev

    a = json.loads(
        (prev / "review.html")
        .read_text()
        .split('type="application/json">')[1]
        .split("</script>")[0]
    )["forks"]
    if len(a) != 96:
        raise ValueError("wrong diagnostic panel")
    counts = Counter()
    roots = set()
    for t in a:
        x, b, c, y = (t["results"][k] for k in ("binary", "build", "combat", "braid"))
        diff = int(y["high"]) - int(b["high"]) - int(c["high"]) + int(x["high"])
        if diff:
            roots.add(t["seed"])
            counts.update(
                terms=1,
                net=diff,
                four_wins=all(v["won"] for v in (x, b, c, y)),
                different_deck=y["cards"] != c["cards"],
            )
    counts["openings"] = len(roots)
    print(counts, flush=True)
    write(ROOT / "previous.json", counts)


def interaction(rows):
    """Dimensions [opening, character, binary/build/combat/both, win/high/payment]."""
    a = np.asarray(rows, float)
    if a.shape != (len(CROSS), 2, 4, 3):
        raise ValueError("unpaired data")
    x, b, c, y = a.mean(axis=1).transpose(1, 0, 2)
    delta = y - b - c + x
    sample = np.random.default_rng(414).integers(0, len(a), (5000, len(a)))
    low, high = np.quantile(delta[sample].mean(axis=1), [0.025, 0.975], axis=0)
    return {
        k: [p, l, u]
        for k, p, l, u in zip(
            ("win", "high", "reward"), delta.mean(axis=0), low, high, strict=True
        )
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("menus", "reserve", "cross"))
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    if args.mode == "reserve":
        diagnose_previous()
        reserve()
    elif args.mode == "menus":
        menus()
    else:
        switches(args.jobs)
