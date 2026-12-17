"""Post-training attribution of how much evidence reached the ranker and PPO."""

import json
from collections import Counter, defaultdict

import numpy as np

from effect_rules import load_vocab
from pulse_reward import Pulse
from replica_probe import scores
from tempo_data import collect_sample
from tempo_fit import comparisons, preferences, validated
from tempo_trial import ARMS, ROOT, actors
from v5_report import CARDS
from v9_collect import ROLES


def options(row, col):
    return [
        (int(kind), int(row["cat"][i, col]))
        for kind, i in zip(row["cls_kind"], row["cls_tok"], strict=True)
    ]


def audit(*, data=collect_sample, trained=None, objectives=None, files=actors):
    import torch

    from v8_model import N, read_policy

    torch.set_num_threads(2)
    if trained is None:
        trained = {label: validated(label) for label in ARMS}
    if objectives is None:
        objectives = {k: k for k in ARMS}
    sample, menus, _, info = data()
    if any(d["training"] != info for d in trained.values()):
        raise ValueError("inconsistent rollout reconstruction")
    v = load_vocab()
    col = N.C.XC["X_ID_MAIN"]
    cuts = {k: Pulse(k).reference["cut"] for k in ROLES}
    counts = {k: defaultdict(Counter) for k in ROLES}
    source = defaultdict(Counter)
    outcomes = defaultdict(Counter)
    named = {}

    def get(opts):
        return {
            j: v[o][1].removesuffix("_CARD")
            for j, (kind, o) in enumerate(opts)
            if kind == 17
        }

    for (role, combat, _), rows in sample.items():
        if combat:
            continue
        for r in rows:
            if r["dtype"] != 10 or r["n_classes"] < 2:
                continue
            names = get(options(r, col))
            for key in set(names.values()):
                counts[role][key]["offers"] += 1
            if r["a"] in names:
                counts[role][names[r["a"]]]["taken"] += 1
    for i, (role, _, group, r, grid, opts) in enumerate(menus):
        if options(r, col) != list(map(tuple, opts)):
            raise ValueError("mismatched options")
        names = named[i] = get(opts)
        source[role].update(set(names.values()))
        m = outcomes[group]
        m["runs"] += int(grid[:, :, 0].size)
        m["wins"] += int(grid[:, :, 0].sum())
        m["new_axis_wins"] += int((grid[:, :, 2] > grid[:, :, 1]).sum())
        m["pulse_high"] += int((grid[:, :, 1] >= cuts[role]).sum())
        m["win_tied"] += int(not list(comparisons(grid, 0)))
        diffs = []
        for chan in (1, 2):
            diffs.append(
                {
                    (min(a, b), max(a, b)): int(a > b)
                    for a, b, _ in comparisons(grid, chan)
                }
            )
        p, q = diffs
        m["quality_union"] += len(p.keys() | q.keys())
        m["quality_reversed"] += sum(p[t] != q[t] for t in p.keys() & q.keys())
        m["quality_new_or_tied"] += len(p.keys() ^ q.keys())
        for j, key in names.items():
            c = counts[role][key]
            c["menus"] += 1
            c["attempts"] += len(grid)
            c["wins"] += int(grid[:, j, 0].sum())
            c["high"] += int((grid[:, j, 1] >= cuts[role]).sum())
            c["engine_higher"] += int((grid[:, j, 2] > grid[:, j, 1]).sum())
    public = [row for _, _, _, row, _, _ in menus]
    for label in ("start", *objectives):
        z = scores(read_policy(files(label)[-1])[0].eval(), public)
        for i, (role, *_) in enumerate(menus):
            for j, key in named[i].items():
                counts[role][key][label + "_selected"] += int(np.argmax(z[i]) == j)
                counts[role][key][label + "_gap_sum"] += float(max(z[i]) - z[i][j])
        if label == "start":
            continue
        terms, profile = preferences(menus, objectives[label])
        if profile != trained[label]["rank"]["comparisons"]:
            raise ValueError("preference schedule changed")
        for i, a, b, w in terms:
            role = menus[i][0]
            for j, sign in [(a, 1), (b, -1)]:
                if j in named[i]:
                    c = counts[role][named[i][j]]
                    c[label + "_for" if sign == 1 else label + "_against"] += w
    return {
        "replay": info["sample_sha256"],
        "rollouts": dict(outcomes),
        "distinct": {k: len(source[k]) for k in ROLES},
        "observed_only": {k: {c: dict(counts[k][c]) for c in CARDS[k]} for k in ROLES},
    }


if __name__ == "__main__":
    (ROOT / "evidence.json").write_text(json.dumps(audit(), indent=2, allow_nan=False))
