"""Audit all card identities after training. Never used by the optimizer."""

import csv
import json
from collections import Counter, defaultdict

import torch

from effect_rules import load_vocab
from v8_model import N
from v9_collect import ROLES, ROOT, read
from v9_train import prepare, restore
from v96_run import BLOCK, GRID, MODEL, OUT, SOURCE
from v96_run import CONTROL as PARENT


def observe(result, options, chosen, vocab, stage, won=None):
    names = {
        i: vocab[k][1].removesuffix("_CARD")
        for i, (kind, k) in enumerate(options)
        if kind == 17
    }
    for name in set(names.values()):
        result[name][stage + "_offered"] += 1
    if chosen in names:
        c = result[names[chosen]]
        c[stage + "_chosen"] += 1
        if won is not None:
            c[stage + "_in_winning_runs"] += int(won)


def audit(folder, model):
    vocab = load_vocab()
    counts = {r: defaultdict(Counter) for r in ROLES}
    tasks = [(r, s, folder / "train" / f"{r}-{s}.gz") for s in BLOCK for r in ROLES]
    for r, _, p in tasks:
        parent, *branches = read(p)
        offers = {i: opts for _, _, opts, _, i in parent["picks"]}
        for g in branches:
            root, _, rep, a, _ = g["fork"]
            if rep == 0:
                observe(counts[r], offers[root], a, vocab, "forced")
            for _, _, opts, c, _ in g["picks"]:
                observe(counts[r], opts, c, vocab, "suffix", g["won"])
    groups, _, stats = prepare(
        tasks,
        restore(SOURCE)[0],
        json.loads((ROOT / "calibration.json").read_text()),
        BLOCK.start,
        build_lam=1.0,
    )
    if stats != json.loads((model / "summary.json").read_text())["training"]:
        raise ValueError("changed training data")
    for r in ROLES:
        for row in groups[r, False, True]:
            if row["dtype"] != 10:
                continue
            options = list(
                zip(
                    row["cls_kind"],
                    row["cat"][row["cls_tok"], N.C.XC["X_ID_MAIN"]],
                    strict=True,
                )
            )
            observe(counts[r], options, row["a"], vocab, "ppo", row["target"][0])
    return counts


def main():
    if not (OUT / "evaluated").exists():
        raise ValueError("no evaluation")
    torch.set_num_threads(2)
    a, b = audit(GRID, PARENT), audit(OUT, MODEL)
    with (OUT / "coverage.csv").open("w") as stream:
        w = csv.writer(stream, lineterminator="\n")
        fields = [
            stage + "_" + field
            for stage in ["suffix", "ppo"]
            for field in ["offered", "chosen", "in_winning_runs"]
        ]
        w.writerow(
            [
                "role",
                "card",
                "forced_options",
                *[t + "_" + field for t in ["T1", "T4"] for field in fields],
            ]
        )
        for role in ROLES:
            for name in sorted(set(a[role]) | set(b[role])):
                x, y = a[role][name], b[role][name]
                if x["forced_chosen"] != y["forced_chosen"]:
                    raise ValueError("intervention mismatch")
                w.writerow(
                    [
                        role,
                        name,
                        x["forced_chosen"],
                        *[z[f] for z in (x, y) for f in fields],
                    ]
                )


if __name__ == "__main__":
    main()
