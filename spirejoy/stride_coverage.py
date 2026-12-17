"""Post-fit inspection of exposure. Never imported by training or rollout code."""

import json
from collections import Counter

from effect_rules import load_vocab
from stride_collect import ROOT, TRAIN, verify_panel
from stride_data import FIT, HOLD, dataset
from stride_events import windows
from stride_fit import validate
from v5_report import CARDS
from v9_collect import ROLES, read


def names(vocab, opts):
    return {
        j: vocab[code][1].removesuffix("_CARD")
        for j, (kind, code) in enumerate(opts)
        if kind == 17
    }


def occurrences(paths, h, name):
    """Counts include pre-existing copies, not just a specific offered instance."""
    by_path = [
        Counter(
            e[0]
            for battle in g["suffix"][:h]
            for _, (_, _, _, e) in battle["events"]
            if e[0] in ("play", "draw") and e[2].removesuffix("_CARD") == name
        )
        for g in paths
    ]
    return {event: sum(v[event] for v in by_path) for event in ("draw", "play")} | {
        "played": sum(v["play"] > 0 for v in by_path)
    }


def counts(role, vocab, sample, column):
    stats = {name: Counter() for name in CARDS[role]}
    total = Counter()
    for row in sample[role, False, False]:
        if row["dtype"] == 10:
            total["sample"] += 1
            options = zip(
                row["cls_kind"], row["cat"][row["cls_tok"], column], strict=True
            )
            cards = names(vocab, options)
            for k in set(cards.values()) & stats.keys():
                stats[k]["sample"] += 1
                stats[k]["sample_take"] += int(cards.get(row["a"]) == k)
    for s in TRAIN:
        main, *children = read(ROOT / "train" / f"{role}-{s}.gz")
        roots = {
            i: x.shape[2]
            for i, x in windows(children, 2)
            if x is not None and x.shape[1] > 1
        }
        split = "fit" if s in FIT else "held"
        for _, _, opts, chosen, i in main["picks"]:
            cards = names(vocab, opts)
            if s in FIT:
                total["natural"] += 1
                for k in set(cards.values()) & stats.keys():
                    stats[k]["natural"] += 1
                    stats[k]["natural_take"] += int(cards.get(chosen) == k)
            if i not in roots:
                continue
            total[split] += 1
            for j, k in cards.items():
                if k not in stats:
                    continue
                paths = [g for g in children if g["fork"][0] == i and g["fork"][3] == j]
                if len(paths) != 2:
                    raise ValueError("unexpected branch count")
                stats[k][split] += 1
                for event, count in occurrences(paths, roots[i], k).items():
                    stats[k][split + "_" + event] += count
    if any(
        x["sample"] > x["natural"] or x["sample_take"] > x["natural_take"]
        for x in stats.values()
    ):
        raise ValueError("sample not a subset")
    return {"cards": stats, "total": total}


def run():
    from v8_model import N

    verify_panel(ROOT / "train", TRAIN)
    sample, _, info = dataset(FIT)
    if info != validate("stride")["training"] or tuple(FIT) + tuple(HOLD) != tuple(
        TRAIN
    ):
        raise ValueError("inconsistent data")
    vocab = load_vocab()
    audit = {k: counts(k, vocab, sample, N.C.XC["X_ID_MAIN"]) for k in ROLES}
    print({k: v["total"] for k, v in audit.items()})
    result = {"inputs": info["inputs"], "roles": audit}
    (ROOT / "coverage.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
