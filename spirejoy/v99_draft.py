"""Decompose fork comparisons by legal action kind after training."""

import json
from collections import Counter, defaultdict

import torch

from v8_model import read_policy
from v9_collect import weights
from v9_run import done
from v95_transfer import ARCHIVE, audit
from v98_run import BLOCK, PREV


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
def run(
    control,
    model,
    dest,
    *,
    second=None,
    second_folder=None,
    first_folder=None,
    boss_pool="peak",
    tail=False,
):
    if not all(done(m) for m in (control, model)):
        raise ValueError("missing actors")
    nets = [read_policy(weights(m)[0])[0].eval() for m in (control, model)]
    summary, details = {}, {}
    law = "tail4_all" if tail else "explore4_all"
    panels = [
        (
            "training",
            ((first_folder or dest / "A") if tail else PREV) / "train",
            True,
            law,
            BLOCK,
        ),
        (
            "historical_disjoint",
            ARCHIVE / "train",
            False,
            "train",
            list(BLOCK) + list(second or []),
        ),
    ]
    if second is not None:
        panels.append(
            (
                "training_B",
                (second_folder or dest) / "train",
                True,
                law,
                second,
            )
        )
    for label, folder, fitted, mode, block in panels:
        stats = defaultdict(lambda: defaultdict(Counter))

        def record(role, kinds, pairs, z, grid, stats=stats):
            breakdown(stats[role], kinds, pairs, z, grid)

        summary[label] = audit(
            folder,
            nets,
            fitted,
            expected_mode=mode,
            record=record,
            block=block,
            boss_pool=boss_pool,
        )
        for role, results in summary[label].items():
            if sum(c["pairs"] for c in stats[role].values()) != results["pairs"]:
                raise ValueError("inconsistent label counts")
        details[label] = stats
    count = sum(x["pairs"] for x in summary["training"].values())
    validated = False
    for m in (control, model):
        saved = json.loads((m / "summary.json").read_text())
        if (
            saved.get("boss_pool", "peak") != boss_pool
            or saved.get("tail", False) != tail
        ):
            continue
        # This diagnostic always uses the four original draws, including
        # comparisons where both policies used eight draws for training.
        if saved.get("ranking_repeats", 4) == 8:
            report = json.loads((m.parent / "repeats.json").read_text())
            if saved["rank_grid_sha256"] != report["rank_grid_sha256"]:
                raise ValueError("unmatched four-draw reference")
            for key, label in (("A", "training"), ("B", "training_B")):
                for role, stats in report["batches"][key].items():
                    if summary[label][role]["pairs"] != stats["original"]:
                        raise ValueError("unexpected original comparison count")
            validated = True
            continue
        validated = True
        if count != saved.get("pairs_A", saved["ranking"]["pairs"]):
            raise ValueError("unexpected comparison count")
        if (
            second is not None
            and "pairs_A" in saved
            and sum(x["pairs"] for x in summary["training_B"].values())
            != saved["ranking"]["pairs"]
        ):
            raise ValueError("unexpected second comparison count")
    if not validated:
        raise ValueError("no checkpoint backing this score")
    prefix = "" if boss_pool == "peak" else boss_pool + "-"
    for path, data in [("transfer", summary), ("draft", details)]:
        (dest / (prefix + path + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
