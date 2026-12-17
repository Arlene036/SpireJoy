"""Read-only diagnostics for policy inertia and coverage. No learner imports."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from effect_rules import load_vocab
from v5_report import CARDS
from v8_fork import TEST, path
from v8_fork_replay import DISCARD_EXAMPLES, screens
from v8_model import N, pack, read_policy
from v9_collect import PARENT, ROLES, ROOT, read, weights
from v9_data import pairs
from v9_score import fights, score


def name(vocab, key):
    return vocab[key][1].removesuffix("_CARD")


def discard_support(row, vocab):
    ids = row["cat"][:, N.C.XC["X_ID_MAIN"]]
    return sum(
        round(float(row["cont"][j, N.C.SCTX_C["COUNT"]]) * 5)
        for j in np.flatnonzero(row["sec"] == N.C.SEC["DECK"])
        if name(vocab, ids[j]) in DISCARD_EXAMPLES
    )


def option_stats(logits, indices):
    # Compare the best copy with the best legal logit. Pool probability
    # across copies but count an offer at most once per menu.
    p = np.exp(logits - logits.max())
    return (
        int(logits.argmax() in indices),
        float(logits.max() - logits[indices].max()),
        float(p[indices].sum() / p.sum()),
    )


@torch.no_grad()
def diagnostics(role, vocab, nets):
    rows = []
    for s in TEST:
        p = path("fork", role, s)
        with gzip.open(p) as f:
            game = json.load(f)
        rows.extend(screens(p.with_suffix(".screens.gz"), game))
    rows.sort(key=lambda r: r["n_tok"])
    data = defaultdict(list)
    for start in range(0, len(rows), 24):
        group = rows[start : start + 24]
        batch = pack(group)
        by_model = {
            key: net.policy(batch).double().numpy() for key, net in nets.items()
        }
        for j, r in enumerate(group):
            seen = defaultdict(list)
            for i, (kind, key) in enumerate(r["opts"]):
                if kind == 17:
                    seen[name(vocab, key)].append(i)
            for card, indices in seen.items():
                strata = ["all"]
                if card == "MASTER_PLANNER":
                    strata.append(
                        "discard_2plus"
                        if discard_support(r, vocab) >= 2
                        else "discard_0to1"
                    )
                for label, z in by_model.items():
                    v = option_stats(z[j, : r["n_classes"]], indices)
                    for stratum in strata:
                        data[card, stratum, label].append(v)
    for (card, group, label), obs in sorted(data.items()):
        a, g, p = np.array(obs).T
        base = np.array(data[card, group, "V8-B"])[:, 1]
        yield {
            "role": role,
            "card": card,
            "stratum": group,
            "policy": label,
            "offers": len(a),
            "taken": int(a.sum()),
            "within_one": int((g <= 1).sum()),
            "mean_probability": float(p.mean()),
            "median_gap": float(np.median(g)),
            "mean_delta_gap": float((g - base).mean()),
        }


def exposure(role, vocab, n):
    table = json.loads((ROOT / "calibration.json").read_text())
    result = defaultdict(Counter)
    for i in range(n):
        folder = ROOT / "r0" / f"{i:02d}" / ("V9-data" if i else "initial")
        files = sorted(folder.glob(role + "-*.gz"))
        if len(files) != 8:
            raise ValueError("Incomplete rollout")
        for file in files:
            main, *branches = read(file)
            roots = defaultdict(list)
            for g in branches:
                roots[g["fork"][0]].append(g)
            for _, _, opts, choice, root in main["picks"]:
                card_ids = defaultdict(list)
                for j, (kind, key) in enumerate(opts):
                    if kind == 17:
                        card_ids[name(vocab, key)].append(j)
                for card, indices in card_ids.items():
                    result[card]["natural_offers"] += 1
                    result[card]["natural_picks"] += int(choice in indices)
                if root not in roots:
                    continue
                grid = np.full((4, len(opts), 2), np.nan)
                for g in roots[root]:
                    _, _, rep, a, total = g["fork"]
                    if total != len(opts) or np.isfinite(grid[rep, a]).any():
                        raise ValueError("invalid intervention")
                    w = int(g["won"])
                    grid[rep, a] = w, w * score(fights(g), table, role)["S"]
                    if opts[a][0] != 17:
                        continue
                    card = name(vocab, opts[a][1])
                    c = result[card]
                    c["forced"] += 1
                    c["forced_won"] += w
                    c["boss_logged"] += bool(g["bosses"])
                    c["same_name_played"] += any(
                        e[0] == "play" and e[2].removesuffix("_CARD") == card
                        for b in g["bosses"].values()
                        for _, (_, _, _, e) in b["events"]
                    )
                preferred = pairs(grid, 0.8)
                for card, indices in card_ids.items():
                    c = result[card]
                    c["fork_menus"] += 1
                    c["positive_pairs"] += sum(
                        i in indices and j not in indices for i, j in preferred
                    )
                    c["negative_pairs"] += sum(
                        j in indices and i not in indices for i, j in preferred
                    )
                    c["no_comparison"] += int(
                        not any((i in indices) != (j in indices) for i, j in preferred)
                    )
    for card in sorted(set(result) | set(CARDS[role])):
        keys = "natural_offers natural_picks fork_menus forced forced_won boss_logged same_name_played positive_pairs negative_pairs no_comparison"
        yield dict(role=role, card=card, **{k: result[card][k] for k in keys.split()})


def save(stem, rows):
    with Path("results", stem).open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    updates = [i for i in (1, 4) if (ROOT / f"quick-{i}" / "complete").exists()]
    models = {
        "V8-B": PARENT,
        **{f"V9-{u}": ROOT / "r0" / f"{u - 1:02d}" / "V9" for u in updates},
    }
    nets = {k: read_policy(weights(d)[0])[0] for k, d in models.items()}
    from v9_eval import matched

    actors = {
        "V8-B": weights(PARENT),
        **{key: weights(ROOT / "r0/00" / key) for key in ("W", "P", "F", "V9")},
    }
    matched(actors, Path("results/v9-common-menu.json"))
    vocab = load_vocab()
    save("v9-margins.csv", [row for r in ROLES for row in diagnostics(r, vocab, nets)])
    save(
        "v9-exposure.csv",
        [row for r in ROLES for row in exposure(r, vocab, max(updates))],
    )
