"""Evaluation only. The trainer never imports community outcomes or human labels."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from effect_rules import load_vocab
from v5_report import CARDS
from v8_fork import TEST as OLD_TEST
from v8_fork import path as old_path
from v8_fork import weights as historical
from v8_fork_replay import DISCARD_EXAMPLES, predict, screens
from v8_model import N, read_policy
from v9_collect import ROLES, ROOT, collect, read
from v9_score import fights, score

REFS = {
    "Instinct": historical("instinct"),
    "V8-B": historical("parent"),
    "Fork-L": historical("extended"),
}


def community(role):
    with Path("results/v8-fork.csv").open() as f:
        return {
            r["card"]: (int(r["community_taken"]), int(r["community_offered"]))
            for r in csv.DictReader(f)
            if r["role"] == role and r["community_offered"]
        }


def gap(cnt, role):
    human = community(role)
    common = [
        c
        for c, (k, n) in human.items()
        if n >= 100 and all(offered[c] >= 10 for _, offered in cnt.values())
    ]
    den = sum(n for k, n in human.values())
    n = sum(human[c][1] for c in common)
    result = {
        "cards": len(common),
        "coverage": n / den,
        "missing": sorted(set(human) - set(common)),
    }
    for label, (take, offer) in cnt.items():
        diff = [abs(take[c] / offer[c] - human[c][0] / human[c][1]) for c in common]
        result[label] = {
            "weighted_pp": 100
            * sum(d * human[c][1] for d, c in zip(diff, common, strict=True))
            / n
            if n
            else None,
            "equal_pp": float(100 * np.mean(diff)) if n else None,
        }
    return result


def summarize(games, role, table):
    v = load_vocab()
    take, offer = Counter(), Counter()
    skips, menus = Counter(), Counter()
    samples = []
    battles = []
    sensitivity = []
    last = []
    auto_wins = 0
    for g in games:
        for act, _, opts, c, _ in g["picks"]:
            names = {
                i: v[key][1].removesuffix("_CARD")
                for i, (kind, key) in enumerate(opts)
                if kind == 17
            }
            if not names:
                continue
            offer.update(set(names.values()))
            menus[act] += 1
            skips[act] += int(opts[c][0] == 18)
            if c in names:
                take[names[c]] += 1
        w = int(g["won"])
        raw = fights(g, detail=True)
        result = score(raw, table, role)
        s = result["S"]
        if w:
            battles.extend(raw)
            last.append(result["last"])
            auto_wins += any(b["stats"].get("discard_auto", 0) for b in raw)
            sensitivity.append(score(fights(g, 12), table, role)["S"])
        samples.append([w, w * s, len(g["deck"]), g["removals"]])
    a = np.array(samples)
    wins = a[:, 0] == 1
    sizes = a[wins, 2]
    summary = {
        "runs": len(a),
        "wins": int(wins.sum()),
        "W": float(wins.mean()),
        "J": float(a[:, 1].mean()),
        "S_win": float(a[wins, 1].mean()) if len(sizes) else None,
        "size_win": float(sizes.mean()) if len(sizes) else None,
        "size_quartiles": np.quantile(sizes, [0.25, 0.5, 0.75]).tolist()
        if len(sizes)
        else None,
        "under30": int((sizes < 30).sum()),
        "shop_removals": int(a[:, 3].sum()),
        "act_skips": [[skips[i], menus[i]] for i in range(1, 4)],
        "human_joy": None,
        "human_transfer": None,
    }
    summary["skips"] = [sum(skips.values()), sum(menus.values())]
    if battles:
        summary["boss_count"] = len(battles)
        summary["win_boss_means"] = {
            k: float(np.mean([b[k] for b in battles]))
            for k in ("access", "sustain", "link", "turns")
        }
        summary["win_boss_means"]["effective_extra_per_turn"] = sum(
            sum(b["extra"]) for b in battles
        ) / sum(len(b["extra"]) for b in battles)
        summary["discard_auto_full"] = sum(
            b["stats"].get("discard_auto", 0) for b in battles
        )
        summary["discard_auto_wins"] = auto_wins
        summary["saturated_wins"] = int((a[wins, 1] == 1).sum())
        summary["zero_score_wins"] = int((a[wins, 1] == 0).sum())
        summary["S_last_win"] = float(np.mean(last))
        summary["S12_win"] = float(np.mean(sensitivity))
    return summary, (take, offer), a


def paired(a, b):
    rng = np.random.default_rng(9963)
    ix = rng.integers(len(a), size=(2000, len(a)))

    def metrics(x):
        wins = x[:, :, 0].sum(1)
        return np.stack(
            [
                x[:, :, 0].mean(1),
                x[:, :, 1].mean(1),
                x[:, :, 1].sum(1) / np.maximum(wins, 1),
                (x[:, :, 2] * x[:, :, 0]).sum(1) / np.maximum(wins, 1),
            ],
            1,
        )

    d = metrics(a[ix]) - metrics(b[ix])
    valid = (a[ix, 0].sum(1) > 0) & (b[ix, 0].sum(1) > 0)
    return {
        key: np.quantile(diff, [0.025, 0.975]).tolist() if len(diff) else None
        for j, key in enumerate(["W", "J", "S_win", "size_win"])
        for diff in [d[:, j] if j < 2 else d[valid, j]]
    }


def report(paths, stem, *, anchor="V8-B"):
    table = json.loads((ROOT / "calibration.json").read_text())
    result = {}
    records = []
    for role in ROLES:
        cnt = {}
        vectors = {}
        stats = {}
        indices = None
        for name, tasks in paths.items():
            keys = [s for who, s, p in tasks if who == role]
            if indices is not None and indices != keys:
                raise ValueError("unpaired starts")
            indices = keys
            games = [read(p)[0] for who, s, p in tasks if who == role]
            stats[name], cnt[name], vectors[name] = summarize(games, role, table)
        for name, v in vectors.items():
            if name != anchor and anchor in vectors:
                stats[name]["delta_vs_parent_95"] = paired(v, vectors[anchor])
        if anchor in vectors:
            base = vectors[anchor]
            for name, v in vectors.items():
                common = (v[:, 0] == 1) & (base[:, 0] == 1)
                stats[name]["common_wins"] = int(common.sum())
                stats[name]["common_delta_S"] = (
                    float((v[common, 1] - base[common, 1]).mean())
                    if common.any()
                    else None
                )
                stats[name]["common_delta_size"] = (
                    float((v[common, 2] - base[common, 2]).mean())
                    if common.any()
                    else None
                )
        result[role] = {"community_gap": gap(cnt, role), "policies": stats}
        human = community(role)
        for card in sorted(
            set(human).union(CARDS[role], *(set(off) for take, off in cnt.values()))
        ):
            line = [role, card, *human.get(card, ("", ""))]
            for take, off in cnt.values():
                line.extend([take[card], off[card]])
            records.append(line)
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False))
    with stem.with_suffix(".csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            [
                "role",
                "card",
                "community_taken",
                "community_offered",
                *[f"{k}_{col}" for k in paths for col in ("taken", "offered")],
            ]
        )
        w.writerows(records)
    return result


@torch.no_grad()
def matched(policy, stem, *, anchor="V8-B"):
    # Pre-existing public snapshots of the historical fork policy. No trajectories
    # or IDs are passed back into learning, even when the greedy choice changes.
    nets = {key: read_policy(files[0])[0] for key, files in policy.items()}
    vocab = load_vocab()
    prior = nets[anchor].prior.numpy()
    draw = N.C.PRIOR_COLUMNS.index("DRAW")
    energy = N.C.PRIOR_COLUMNS.index("ENERGY")
    result = {}
    for role in ROLES:
        rows = []
        for s in OLD_TEST:
            path = old_path("fork", role, s)
            with gzip.open(path) as f:
                g = json.load(f)
            rows.extend(screens(path.with_suffix(".screens.gz"), g))
        predict(nets, rows)
        counters = {label: Counter() for label in policy}
        counts = {}
        for r in rows:
            ids = r["cat"][:, N.C.XC["X_ID_MAIN"]]
            relics = {vocab[k][1] for k in ids[r["sec"] == N.C.SEC["RELIC"]]}
            deck = Counter()
            for j in np.flatnonzero(r["sec"] == N.C.SEC["DECK"]):
                deck[ids[j]] += round(float(r["cont"][j, N.C.SCTX_C["COUNT"]]) * 5)
            disc = sum(
                n
                for k, n in deck.items()
                if vocab[k][1].removesuffix("_CARD") in DISCARD_EXAMPLES
            )
            many = sum(n for k, n in deck.items() if prior[k, draw] > 0) >= 0.15 * sum(
                deck.values()
            )
            offers = {i: k for i, (kind, k) in enumerate(r["opts"]) if kind == 17}
            for label in policy:
                c = counters[label]
                c["menus"] += 1
                c["changed"] += int(r[label] != r[anchor])
                c["tv"] += float(
                    0.5 * np.abs(np.subtract(r[label + "_p"], r[anchor + "_p"])).sum()
                ) / len(rows)

            def audit(key, positions, r=r, counts=counts):
                if not positions:
                    return
                entry = counts.setdefault(key, Counter())
                entry["offers"] += 1
                for label in policy:
                    entry[label] += int(r[label] in positions)
                    entry[label + "_mass"] += sum(r[label + "_p"][j] for j in positions)

            audit(
                "energy_high_draw" if many else "energy_low_draw",
                [i for i, k in offers.items() if prior[k, energy] > 0],
            )
            for card in CARDS[role]:
                positions = [
                    i
                    for i, k in offers.items()
                    if vocab[k][1].removesuffix("_CARD") == card
                ]
                audit(card, positions)
                if card == "MASTER_PLANNER":
                    audit("discard_2plus" if disc >= 2 else "discard_0to1", positions)
                if card in ("ENVENOM", "CORROSIVE_WAVE"):
                    audit("skull_" + str("SNECKO_SKULL" in relics), positions)
        result[role] = {"policies": counters, "strata": counts}
    stem.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def evaluate(policy, starts, dest, jobs=8):
    paths = {
        key: collect(dest / key, files, starts, "eval", jobs)
        for key, files in policy.items()
    }
    return report(paths, dest / "results")
