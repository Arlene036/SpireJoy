"""Decompose fork comparisons by legal action kind after training."""

import json
from collections import Counter, defaultdict

import torch

from v8_model import read_policy
from v9_collect import weights
from v9_run import done
from v95_transfer import ARCHIVE, audit
from v98_run import PREV


def classify(kinds, i, j):
    if kinds[i] == kinds[j] == 17:
        return "card_over_card"
    if kinds[i] == 17 and kinds[j] == 18:
        return "card_over_skip"
    if kinds[i] == 18 and kinds[j] == 17:
        return "skip_over_card"
    return "other"


def breakdown(entries, kinds, pairs, scores, grid):
    for i, j in pairs:
        c = entries[classify(kinds, i, j)]
        c["pairs"] += 1
        c["all_win"] += int(grid[:, [i, j], 0].all())
        before, after = scores[:, i] - scores[:, j]
        c["correct_before"] += int(before > 0)
        c["correct_after"] += int(after > 0)
        c["margin_improved"] += int(after > before)
        c["margin_gain_sum"] += float(after - before)


@torch.no_grad()
def run(control, model, dest):
    if not all(done(m) for m in (control, model)):
        raise ValueError("missing actors")
    nets = [read_policy(weights(m)[0])[0].eval() for m in (control, model)]
    summary, details = {}, {}
    for label, folder, fitted, mode in [
        ("training", PREV / "train", True, "explore4_all"),
        ("historical_disjoint", ARCHIVE / "train", False, "train"),
    ]:
        stats = defaultdict(lambda: defaultdict(Counter))

        def record(role, kinds, pairs, z, grid, stats=stats):
            breakdown(stats[role], kinds, pairs, z, grid)

        summary[label] = audit(folder, nets, fitted, expected_mode=mode, record=record)
        for role, results in summary[label].items():
            if sum(c["pairs"] for c in stats[role].values()) != results["pairs"]:
                raise ValueError("inconsistent label counts")
        details[label] = stats
    count = sum(x["pairs"] for x in summary["training"].values())
    for m in (control, model):
        if count != json.loads((m / "summary.json").read_text())["ranking"]["pairs"]:
            raise ValueError("unexpected comparison count")
    for path, data in [("transfer", summary), ("draft", details)]:
        (dest / (path + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
