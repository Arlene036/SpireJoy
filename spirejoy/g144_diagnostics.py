"""Paired tests on pre-existing menu states, using independent continuation outcomes."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import g138_model as model
import g140_train as base
import g141_train as towers
import g142_train as calibrator
import g143_ending as ending
import g144_play as play
from g26_eval import HEROES, encode
from g56_policy import offset
from g57_context import soft
from g128_train import logits, unpack
from g142_diagnostics import compare, drafts, effect
from v8_collect import digest

CONTRASTS = [
    ("wide", "parent"),
    ("weak", "parent"),
    ("joint", "weak"),
    ("joint", "wide"),
    ("joint", "parent"),
]
COMBAT = CONTRASTS + [("parent", "old_raw"), ("joint", "raw"), ("raw", "old_raw")]
DRAFT = (
    CONTRASTS
    + [("joint", key) for key in ("input", "bare", "fixed", "shuffled", "double")]
    + [("input", "bare")]
)


def partition(rows):
    """Cross-tab changes with identical search, so new flips are distinguished from surviving flips."""
    groups = {}
    for t in rows:
        p = t["p"]
        code = "raw" if p["raw"].argmax() != p["old_raw"].argmax() else "same"
        code += "_switch" if p["joint"].argmax() != p["parent"].argmax() else "_same"
        c = groups.setdefault(code, Counter())
        c["n"] += 1
        for a, b in (("raw", "old_raw"), ("joint", "parent"), ("joint", "raw")):
            ka = a + "-" + b
            for field in ("discount", "clear", "passed"):
                delta = t[field][p[a].argmax()] - t[field][p[b].argmax()]
                c[ka + "_" + field] += float(delta)
                c[ka + "_" + field + "_better"] += int(delta > 1e-8)
                c[ka + "_" + field + "_worse"] += int(delta < -1e-8)
    return groups


def impact(rows, pairs):
    result = {}
    for a, b in pairs:
        c = Counter()
        for row in rows:
            delta = effect(row, row["p"][a], row["p"][b])
            changed = delta["switch"]
            c["flips"] += changed
            for f in ("clear", "discount", "passed"):
                v = delta["top_" + f]
                c[f + "_better"] += int(v > 1e-8)
                c[f + "_worse"] += int(v < -1e-8)
                c[f + "_net"] += v
                if not changed and v:
                    raise ValueError("unchanged top")
        result[a + "-" + b] = dict(c)
    return result


@torch.no_grad()
def panel(h, role, rows, models, weights, probes):
    sample = [t for t in rows if t["family"] == role and t["hero"] == h]
    items = []
    counts = Counter()
    for i in range(0, len(sample), 32):
        batch = sample[i : i + 32]
        args, _, _ = unpack([t["case"] for t in batch])
        if role == "draft":
            z = {k: calibrator.raw(m, w, args).numpy() for k, (m, w) in models.items()}
            m, w = models["new"]
            plain = calibrator.raw(m, w * 0, args).numpy()
        else:
            z = {
                k: logits(m, *args[:-1], 0 * args[-1], True).double().numpy()
                for k, (m, _) in models.items()
            }
        for ix, t in enumerate(batch):
            key = (h, t["opening"], t["tag"], t["index"])
            n = len(t["p"])
            e = t["case"][3].numpy()
            row = {name: t[name].mean(0) for name in ("clear", "quality", "passed")}
            row.update(
                key=key,
                discount=(t["full"] - 0.06 * (1 - t["clear"]) * t["quality"]).mean(0),
            )
            if role == "draft":
                cards = t["case"][2].eq(17).numpy()
                x = {
                    "z": z["new"][ix, :n],
                    "plain": plain[ix, :n],
                    "edge": e,
                    "cards": cards,
                }
                p = drafts(x, weights)
                p["parent"] = calibrator.gate.probabilities(
                    z["old"][ix, :n], e, cards, weights["joint"]
                )
                for arm in ("wide", "weak"):
                    p[arm] = calibrator.gate.probabilities(
                        z[arm][ix, :n], e, cards, weights["joint"]
                    )
                if not np.array_equal(p["wide"], p["joint"]) or not np.array_equal(
                    p["weak"], p["parent"]
                ):
                    raise ValueError("unexpected combat leak")
            else:
                scores, status, updated = probes.pop(key)
                if not np.allclose(
                    offset(scores), e[:, 0], atol=1e-5, rtol=0
                ) or not np.array_equal(updated, ending.revise(scores, status)):
                    raise ValueError("mismatched replay")
                counts["worlds"] += len(scores)
                counts["unknown_worlds"] += sum(-2 in x for x in status)
                counts["changed_worlds"] += sum(
                    x != y for x, y in zip(scores, updated, strict=True)
                )
                counts["changed_menus"] += int(scores != updated)
                for x in status:
                    counts.update(map(str, x))
                scale = play.multiplier("joint")[int(role == "prompt")] / 0.30
                old, new = z["old"][ix, :n], z["new"][ix, :n]
                nxt = offset(updated) * scale
                p = {
                    "parent": soft(old + nxt),
                    "wide": soft(z["wide"][ix, :n] + nxt),
                    "weak": soft(z["weak"][ix, :n] + nxt),
                    "joint": soft(new + nxt),
                    "raw": soft(new),
                    "old_raw": soft(old),
                }
            items.append({**row, "p": p})
    pairs = DRAFT if role == "draft" else COMBAT
    print(h, role, len(items), flush=True)
    return {
        "comparisons": compare(items, pairs),
        "top": impact(items, pairs),
        "counts": dict(counts),
        "partition": {} if role == "draft" else partition(items),
        "changes": []
        if role == "draft"
        else [
            [t["key"], int(t["p"]["parent"].argmax()), int(t["p"]["joint"].argmax())]
            for t in items
            if t["p"]["parent"].argmax() != t["p"]["joint"].argmax()
        ],
    }


def main():
    torch.set_num_threads(1)
    info = json.loads(calibrator.OUT.read_text())
    weights = {k: v["parameters"] for k, v in info["models"].items()}
    probes = {tuple(key): v for key, *v in json.loads(ending.OUT.read_text())}
    rows, _ = base.load("hold", model.read(towers.START)[0])
    test = {*play.TEST, *(s for _, _, s, *rest in base.bank.jobs("train"))}
    if any(t["opening"] in test for t in rows):
        raise ValueError("overlap")
    models = {
        k: model.read(play.folder(play.ARMS[v]))
        for k, v in [
            ("old", "parent"),
            ("new", "joint"),
            ("wide", "wide"),
            ("weak", "weak"),
        ]
    }
    groups = {
        h + "/" + r: panel(h, r, rows, models, weights, probes)
        for h in HEROES
        for r in ("draft", "play", "prompt")
    }
    if probes:
        raise ValueError("unmatched menus")
    files = [
        calibrator.OUT,
        ending.OUT,
        base.bank.mark("hold"),
        "g142_diagnostics.py",
        "g144_diagnostics.py",
        "g143_ending.py",
        "g142_train.py",
        "g142_gate.py",
        "g134_diagnostics.py",
        "g140_train.py",
        "g65_panel.py",
        "g142_case.py",
        "g56_policy.py",
    ]
    out = {
        "actors": {k: play.stamp(k) for k in play.NEW},
        "groups": groups,
        "source": {str(f): digest(Path(f)) for f in files},
    }
    Path("results/graph144-diagnostics.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
