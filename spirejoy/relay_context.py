"""Post-training comparison of intact reward menus across real inventory states.

Never imported by a training job. No synthetic action is played. A match
controls act and approximate deck size but leaves many other differences.
"""

import argparse
import gzip
import json
from collections import Counter
from statistics import fmean

import numpy as np

from effect_rules import load_vocab
from relay_cache import ROOT
from relay_trial import weights
from replica_probe import scores
from v9_collect import digest

# Fixed diagnostic lists. Each is intentionally a lower-coverage screen.
DISCARD = ("SURVIVOR", "ACROBATICS", "PREPARED", "DAGGER_THROW", "CALCULATED_GAMBLE")
DRAW_DISCARD = ("ACROBATICS", "PREPARED", "DAGGER_THROW", "CALCULATED_GAMBLE")
ENERGY = ("ADRENALINE", "TACTICIAN", "OUTMANEUVER")
LOOKUP = ("MASTER_PLANNER", "CORROSIVE_WAVE", "GRAND_FINALE", "ADRENALINE")


def supply(deck):
    n = sum(deck.values())
    d = sum(deck[k] for k in DISCARD)
    if n <= 0:
        raise ValueError("missing inventory")
    if d <= 2 and d * 10 <= n:
        return "sparse"
    if (
        d >= 4
        and d * 8 >= n
        and sum(deck[k] for k in DRAW_DISCARD) >= 2
        and any(deck[k] for k in ENERGY)
    ):
        return "dense"
    return "other"


def transplant(state, menu):
    a, b = state["cls_tok"], menu["cls_tok"]
    if state["act"] != menu["act"] or not np.array_equal(
        state["cls_kind"], menu["cls_kind"]
    ):
        raise ValueError("wrong act or action schema")
    if not np.array_equal(state["sec"][a], menu["sec"][b]) or any(
        np.intersect1d(row["pool_tok"], row["cls_tok"]).size for row in (state, menu)
    ):
        raise ValueError("reward token overlaps context")
    out = dict(state, opts=menu["opts"])
    out.pop("choice", None)
    for k in ("cat", "cont", "tok_flags"):
        out[k] = state[k].copy()
        out[k][a] = menu[k][b]
    return out


def inventory(role="Silent"):
    from v8_fork import TEST, path
    from v8_fork_replay import screens
    from v8_model import N

    v = load_vocab()
    c = N.C
    for seed in TEST:
        p = path("fork", role, seed)
        with gzip.open(p) as f:
            game = json.load(f)
        for (floor, _, _), r in zip(
            game["picks"], screens(p.with_suffix(".screens.gz"), game), strict=True
        ):
            if list(r["cls_kind"]) != [17, 17, 17, 18]:
                continue
            deck = Counter()
            for j in np.flatnonzero(r["sec"] == c.SEC["DECK"]):
                ident = r["cat"][j, c.XC["X_ID_MAIN"]]
                deck[v[ident][1]] += round(5 * float(r["cont"][j, c.SCTX_C["COUNT"]]))
            yield seed, floor, r, deck


def sample():
    v = load_vocab()
    groups = {"dense": [], "sparse": []}
    menus = []
    for seed, floor, row, deck in inventory():
        group = supply(deck)
        if group in groups:
            groups[group].append((seed, floor, sum(deck.values()), row))
        for j, (kind, k) in enumerate(row["opts"]):
            if kind == 17 and v[k][1] in LOOKUP:
                menus.append((v[k][1], j, row))
    used = set()
    matches = []
    for seed, floor, n, x in groups["dense"]:
        eligible = [
            (abs(n - m), abs(floor - f), i)
            for i, (s, f, m, y) in enumerate(groups["sparse"])
            if s != seed and abs(n - m) <= 2 and x["act"] == y["act"] and i not in used
        ]
        if eligible:
            dn, df, i = min(eligible)
            used.add(i)
            other = groups["sparse"][i]
            matches.append((seed, other[0], x, other[3], dn, df))
    if not matches:
        raise ValueError("no matched contexts")
    rows = []
    keys = []
    for i, (_, _, x, y, *_) in enumerate(matches):
        for m, (name, j, menu) in enumerate(menus):
            if x["act"] == menu["act"]:
                rows.extend([transplant(y, menu), transplant(x, menu)])
                keys.append((name, i, m, j))
    return (
        rows,
        keys,
        {
            "eligible": {g: len(a) for g, a in groups.items()},
            "pairs": len(matches),
            "distinct_dense_runs": len({a[0] for a in matches}),
            "distinct_sparse_runs": len({a[1] for a in matches}),
            "mean_size_gap": fmean(a[4] for a in matches),
            "mean_floor_gap": fmean(a[5] for a in matches),
            "act": dict(Counter(a[2]["act"] for a in matches)),
        },
    )


def compare(z, keys):
    z = np.array(z, dtype=float).reshape(len(keys), 2, 4)
    if not np.isfinite(z).all():
        raise ValueError("invalid logits")
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    stats = {}
    for card in LOOKUP:
        ix = [i for i, k in enumerate(keys) if k[0] == card]
        if not ix:
            continue
        pos = np.array([keys[i][3] for i in ix])
        paired = np.array([p[i, :, j] for i, j in zip(ix, pos, strict=True)])
        selected = np.array([z[i, :, j] for i, j in zip(ix, pos, strict=True)])
        other = np.stack(
            [np.delete(z[i, :, :3], j, axis=1) for i, j in zip(ix, pos, strict=True)]
        )
        margin = selected - other.max(2)
        rank = 1 + (other > selected[:, :, None]).sum(2)
        versus_skip = selected - z[ix, :, 3]
        first = z[ix].argmax(-1) == pos[:, None]
        stats[card] = {
            "contexts": len({keys[i][1] for i in ix}),
            "menus": len({keys[i][2] for i in ix}),
            "crosses": len(ix),
            "margin_vs_best_other_card": margin.mean(0).tolist(),
            "margin_vs_skip": versus_skip.mean(0).tolist(),
            "higher_vs_best_other_card": int((margin[:, 1] > margin[:, 0]).sum()),
            "leader_excluding_skip": (margin > 0).sum(0).tolist(),
            "mean_card_rank": rank.mean(0).tolist(),
            "rank_improved": int((rank[:, 1] < rank[:, 0]).sum()),
            "rank_worse": int((rank[:, 1] > rank[:, 0]).sum()),
            "top": first.sum(0).tolist(),
            "probability": paired.mean(0).tolist(),
            "peak": paired.max(0).tolist(),
            "higher": int((paired[:, 1] > paired[:, 0]).sum()),
        }
    return stats


def audit(tag):
    import torch

    from v8_model import read_policy

    torch.set_num_threads(2)
    rows, keys, panel = sample()
    if tag == "flux":
        from flux_trial import weights as source
    else:
        source = weights
    actor = source(tag)[-1]
    net = read_policy(actor)[0].eval()
    stats = compare(scores(net, rows), keys)
    d = {
        "actor": digest(actor),
        "order": ["sparse", "dense"],
        "panel": panel,
        "observed": stats,
    }
    (ROOT / f"context-{tag}.json").write_text(
        json.dumps(d, indent=2, allow_nan=False) + "\n"
    )
    print(tag, panel, stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "labels",
        nargs="+",
        choices=("instinct", "parent", "binary", "relay", "continued", "flux"),
    )
    for label in cli.parse_args().labels:
        audit(label)
