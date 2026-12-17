"""Score the frozen pilot on paired starts. Card names are read here only."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from effect_rules import load_vocab
from experience_vector import DIMENSIONS, evidence
from v5_report import CARDS
from v9_collect import (
    CAL,
    PANEL,
    PARENT,
    ROLES,
    ROOT,
    digest,
    read,
    train_starts,
    weights,
)
from vector_pilot import CONTROL, HERE, MODEL, SOURCE, TASTE
from video_rules_audit import check_manifest

POLICIES = {"parent": PARENT, "binary": CONTROL, "rules": MODEL}
DIRS = {
    "parent": ROOT / "pilot" / "V8-B",
    "binary": HERE / "eval-W",
    "rules": HERE / "eval-V9",
}


def games(folder, role, starts):
    for start in starts:
        (g,) = read(folder / f"{role}-{start}.gz")
        if "fork" in g:
            raise ValueError("forced branch in autonomous evaluation")
        yield g


def cut(role):
    if check_manifest(ROOT / "cal", "cal", CAL)[1:] != [
        digest(f) for f in weights(PARENT)
    ]:
        raise ValueError("unexpected calibration actors")
    scores = [TASTE.target(g) for g in games(ROOT / "cal", role, CAL) if g["won"]]
    return float(np.quantile(scores, 0.75))


def panel(folder, role, threshold, *, starts=PANEL):
    vocab = load_vocab()
    taken, offered = Counter(), Counter()
    skips = menus = 0
    rows = []
    for g in games(folder, role, starts):
        for _, _, opts, c, _ in g["picks"]:
            names = {
                i: vocab[k][1].removesuffix("_CARD")
                for i, (kind, k) in enumerate(opts)
                if kind == 17
            }
            if not names:
                continue
            offered.update(set(names.values()))
            if c in names:
                taken[names[c]] += 1
            menus += 1
            skips += opts[c][0] == 18
        e = evidence(g)
        j = TASTE.score(e["vector"]) if e else 0.0
        rows.append(
            {
                "win": int(g["won"]),
                "J": j,
                "high": int(g["won"] and j >= threshold),
                "size": len(g["deck"]),
                "removed": g["removals"],
                **(e["vector"] if e else {}),
                "traced_fraction": e["traced_fraction"] if e else None,
            }
        )
    wins = [r for r in rows if r["win"]]
    report = {
        "starts": len(rows),
        "mean_traced_fraction_wins": mean(r["traced_fraction"] for r in wins)
        if wins
        else None,
        "mean_reward": mean(0.2 * r["win"] + 0.8 * r["J"] for r in rows),
        "wins": len(wins),
        "proxy_high": sum(r["high"] for r in rows),
        "J_per_start": mean(r["J"] for r in rows),
        "win_means": {k: mean(r[k] for r in wins) for k in ("size", "J", *DIMENSIONS)}
        if wins
        else None,
        "under30": sum(r["size"] < 30 for r in wins),
        "menus": menus,
        "skips": skips,
        "removals": sum(r["removed"] for r in rows),
        "observed_only": {k: [taken[k], offered[k]] for k in CARDS[role]},
    }
    return rows, report


def paired(control, other, *, dimensions=DIMENSIONS):
    matches = list(zip(control, other, strict=True))
    common = [(a, b) for a, b in matches if a["win"] and b["win"]]
    delta = np.asarray(
        [[b[k] - a[k] for k in ("win", "J", "high")] for a, b in matches]
    )
    delta = np.column_stack((delta, delta[:, 0] * 0.2 + delta[:, 1] * 0.8))
    rng = np.random.default_rng(9641)
    boot = delta[rng.integers(len(delta), size=(5000, len(delta)))].mean(1)
    return {
        "both_won": len(common),
        "gained": int((delta[:, 0] > 0).sum()),
        "lost": int((delta[:, 0] < 0).sum()),
        "on_shared_wins": {
            k: mean(b[k] - a[k] for a, b in common) for k in ("size", "J", *dimensions)
        }
        if common
        else None,
        "delta_per_start": {
            k: {
                "mean": float(delta[:, i].mean()),
                "interval": np.quantile(boot[:, i], [0.025, 0.975]).tolist(),
            }
            for i, k in enumerate(("win", "J", "high", "reward"))
        },
    }


def matched(*, policies=POLICIES, observe=None, projection=None):
    """Hold public menus fixed so path changes cannot mimic a draft change."""
    import torch

    from v8_fork import TEST, path
    from v8_fork_replay import predict, screens
    from v8_model import read_policy

    torch.set_num_threads(2)
    nets = {
        label: read_policy(projection(p) if projection is not None else weights(p)[0])[
            0
        ].eval()
        for label, p in policies.items()
    }
    result = {}
    vocab = load_vocab()

    def label(row, arm):
        kind, token = row["opts"][row[arm]]
        return (
            vocab[token][1].removesuffix("_CARD")
            if kind == 17
            else "SKIP"
            if kind == 18
            else str(kind)
        )

    for role in ROLES:
        rows = []
        for s in TEST:
            file = path("fork", role, s)
            with gzip.open(file) as f:
                rows.extend(screens(file.with_suffix(".screens.gz"), json.load(f)))
        predict(nets, rows)
        metrics = {"menus": len(rows)}
        if observe is not None:
            metrics["strata"] = observe(role, rows, nets)
        for a, b in (("binary", "rules"), ("parent", "rules"), ("parent", "binary")):
            metrics[b + "_vs_" + a] = {
                "changed": sum(r[a] != r[b] for r in rows),
                "mean_tv": float(
                    mean(
                        np.abs(np.subtract(r[a + "_p"], r[b + "_p"])).sum() / 2
                        for r in rows
                    )
                ),
            }
        transitions = Counter(
            (r["act"], label(r, "binary"), label(r, "rules"))
            for r in rows
            if r["binary"] != r["rules"]
        )
        metrics["changed_picks"] = [
            dict(zip(("act", "binary", "rules", "count"), (*key, n), strict=True))
            for key, n in sorted(transitions.items())
        ]
        result[role] = metrics
    return result


def repeat_check(d):
    """Predict the fourth comparison from the majority sign of the first three."""
    if len(d) != 4 or not np.isfinite(d).all():
        raise ValueError("expected four matched differences")
    direction = np.sign(np.asarray(d)[:3]).sum()
    if (
        abs(direction) < 1
        or max(sum(x > 0 for x in d[:3]), sum(x < 0 for x in d[:3])) < 2
    ):
        return None
    return float(0.5 + 0.5 * np.sign(direction * d[3]))


def exposure(role):
    """Post hoc only. How often was an entire route actually sampled?"""
    from itertools import combinations

    from experience_audit import menus
    from v9_data import pairs
    from vector_pilot import inputs

    vocab = load_vocab()
    full, sampled, selected = Counter(), Counter(), Counter()
    tally = Counter(
        both_perfect=0, consistent=0, passed=0, held_predictions=0, held_credit=0.0
    )
    for who, _, path in inputs():
        if who != role:
            continue
        gameset = read(path)
        offers = {i: opts for _, _, opts, _, i in gameset[0]["picks"]}
        labels = {
            i: {
                j: vocab[k][1].removesuffix("_CARD")
                for j, (kind, k) in enumerate(opts)
                if kind == 17
            }
            for i, opts in offers.items()
        }
        for offered in labels.values():
            full.update(set(offered.values()))
        by_act = {b["fork"][1]: b["fork"][0] for b in gameset[1:]}
        for act, choices in menus(gameset):
            names = labels[by_act[act]]
            sampled.update(set(names.values()))
            grid = np.asarray(
                [
                    [
                        [float(e is not None), TASTE.score(e["vector"]) if e else 0.0]
                        for e in repeat
                    ]
                    for repeat in zip(*choices, strict=True)
                ]
            )
            comparisons = pairs(grid, 0.8)
            selected.update(
                {names[i] for pair in comparisons for i in pair if i in names}
            )
            tally["menus"] += 1
            tally["comparisons"] += len(comparisons)
            for a, b in combinations(range(len(choices)), 2):
                if not grid[:, [a, b], 0].all():
                    continue
                tally["both_perfect"] += 1
                d = 0.8 * (grid[:, a, 1] - grid[:, b, 1])
                credit = repeat_check(d)
                if credit is not None:
                    tally["held_predictions"] += 1
                    tally["held_credit"] += credit
                consistent = max(sum(d > 0), sum(d < 0)) >= 3
                tally["consistent"] += int(consistent)
                tally["passed"] += int((a, b) in comparisons or (b, a) in comparisons)
    return {
        **tally,
        "by_card": {
            k: {
                "natural_menus": full[k],
                "forked_menus": sampled[k],
                "ranked_menus": selected[k],
            }
            for k in CARDS[role]
        },
    }


def report():
    menu = json.loads((HERE / "menus.json").read_text())
    if menu["actors"] != {
        label: digest(weights(p)[0]) for label, p in POLICIES.items()
    }:
        raise ValueError("outdated menu results")
    manifest = {}
    for label, folder in DIRS.items():
        manifest[label] = check_manifest(folder, "eval", PANEL)
        if manifest[label][1:] != [digest(f) for f in weights(POLICIES[label])]:
            raise ValueError("unexpected actors")
    if manifest["binary"][0] != manifest["rules"][0]:
        raise ValueError("mismatched simulator")
    manifest["training"] = check_manifest(SOURCE, "train", train_starts(0, 0))
    manifest["calibration"] = check_manifest(ROOT / "cal", "cal", CAL)
    out = {"manifests": manifest, "weights": vars(TASTE), "training": {}, "roles": {}}
    for name, alpha in [("binary", 0), ("rules", 0.8)]:
        summary = json.loads((POLICIES[name] / "summary.json").read_text())
        if (
            summary["alpha"] != alpha
            or summary["rank_alpha"] != alpha
            or summary["rule_weights"] != vars(TASTE)
            or summary["actors"] != manifest[name][1:]
            or summary["source"] != manifest["parent"][1:]
        ):
            raise ValueError("wrong checkpoint")
        out["training"][name] = {
            k: summary[k]
            for k in (
                "alpha",
                "rank_alpha",
                "training",
                "ppo",
                "ranking",
                "menu_after",
                "gradient",
                "elapsed",
            )
        }
    if out["training"]["binary"]["training"] != out["training"]["rules"]["training"]:
        raise ValueError("unequal training data")
    with Path("results/v8-fork.csv").open() as f:
        community = {
            (r["role"], r["card"]): [
                int(r["community_taken"]),
                int(r["community_offered"]),
            ]
            for r in csv.DictReader(f)
            if r["community_offered"]
        }
    for role in ROLES:
        threshold = cut(role)
        data = {label: panel(path, role, threshold) for label, path in DIRS.items()}
        out["roles"][role] = {
            "threshold": threshold,
            "exposure": exposure(role),
            "policies": {label: r for label, (_, r) in data.items()},
            "community": {k: community[role, k] for k in CARDS[role]},
            "rules_vs_binary": paired(data["binary"][0], data["rules"][0]),
            "rules_vs_parent": paired(data["parent"][0], data["rules"][0]),
            "fixed_menus": menu["stats"][role],
        }
    for field, expected in [
        ("menus", "menus"),
        ("comparisons", "pairs"),
        ("passed", "double_win_4x"),
    ]:
        if (
            sum(r["exposure"][field] for r in out["roles"].values())
            != out["training"]["rules"]["ranking"][expected]
        ):
            raise ValueError("ranking reconstruction disagrees with training")
    return out


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--menus"]:
        snapshot = {
            "actors": {label: digest(weights(p)[0]) for label, p in POLICIES.items()},
            "stats": matched(),
        }
        (HERE / "menus.json").write_text(
            json.dumps(snapshot, indent=2, allow_nan=False)
        )
    else:
        print(json.dumps(report(), indent=2, allow_nan=False))
