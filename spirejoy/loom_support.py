"""Read-only audit of the decisions that actually got policy gradients."""

import json
from collections import Counter

import numpy as np

from effect_rules import load_vocab
from loom_cache import cache_path, hashes, inputs
from loom_trial import ROOT
from stride_coverage import names
from v5_report import CARDS
from v9_collect import ROLES, read
from v9_data import decode


def support():
    from v8_model import N

    # sts2-rs/crates/sts2-e2e/src/contracts.rs, action kinds PLAY and PLAY_TARGET.
    vocab = load_vocab()
    column = N.C.XC["X_ID_MAIN"]
    result = {}
    for child in (False, True):
        by_hero = {role: {k: Counter() for k in CARDS[role]} for role in ROLES}
        for role, s, paths, root in inputs(child):
            stats = by_hero[role]
            with np.load(cache_path(role, s, root), allow_pickle=False) as d:
                if d["hashes"].tolist() != hashes(paths):
                    raise ValueError("different cache")
                keep = set(d["idx"].tolist())
            main, *later = read(paths[0])
            if child:
                opts = next(row[2] for row in main["picks"] if row[4] == root)
                menu = names(vocab, opts)
                for g in later:
                    key = menu.get(g["fork"][3])
                    if key in stats:
                        stats[key]["forced"] += 1
                start = main["end"]
            else:
                start = 0
            for r in decode(paths[1]):
                i = r["index"]
                if i < start or r["n_classes"] <= 1:
                    continue
                if not r["is_combat"] and r["dtype"] != 10:
                    continue
                ids = r["cat"][r["cls_tok"], column]
                if r["is_combat"]:
                    choices = {
                        a: vocab[k][1].removesuffix("_CARD")
                        for a, k in enumerate(ids)
                        if r["cls_kind"][a] in (1, 2)
                    }
                    stem = "play"
                else:
                    choices = names(vocab, zip(r["cls_kind"], ids, strict=True))
                    stem = "draft"
                for name in set(choices.values()) & stats.keys():
                    counter = stats[name]
                    counter[stem + "_legal"] += 1
                    chosen = int(choices.get(r["a"]) == name)
                    counter[stem + "_chosen"] += chosen
                    if i in keep:
                        counter[stem + "_in_batch"] += 1
                        counter[stem + "_chosen_in_batch"] += chosen
        result["suffix" if child else "natural"] = by_hero
    return result


if __name__ == "__main__":
    (ROOT / "support.json").write_text(json.dumps(support(), indent=2) + "\n")
