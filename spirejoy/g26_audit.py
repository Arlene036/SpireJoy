"""Measure graph influence and independently check scratch parameter changes."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, MODELS, OUT, RESULT, STREAM, TEST, encode, read
from g26_play import play

SUBSET = TEST[:64] + TEST[500:564]


def category(k):
    if k == "edges":
        return "graph"
    if k.startswith(("base.blocks.1.", "base.head_combat.", "base.norm.")):
        return "combat"
    if k.startswith(("build.", "norm.", "base.head_ooc.")):
        return "build"
    if k == "base.prior":
        return "static_content"
    return "shared"


def verify():
    import torch

    from g26_model import Scratch

    torch.set_num_threads(1)
    base = Scratch().state_dict()
    result = {}
    for k, name in MODELS.items():
        state = torch.load(
            OUT / name / "scratch.pt", weights_only=True, map_location="cpu"
        )
        if set(state) != set(base):
            raise ValueError("wrong architecture")
        counts = Counter()
        for a, b in state.items():
            if not torch.equal(base[a], b):
                counts[category(a)] += 1
        if counts["static_content"] or (k == "initial" and counts):
            raise ValueError("stale initialization")
        if k in ("pre", "two", "joint") and set(counts) != {
            "build",
            "shared",
            "combat",
            "graph",
        }:
            raise ValueError("missing update")
        result[k] = counts
    return result


def top_changes(g):
    counts = Counter()
    for (_, _, options, _, idx), (i, _, shift, raw, x, z) in zip(
        g["picks"], g["kg"], strict=True
    ):
        if idx != i or np.min(x) < 0 or len(z) != len(options):
            raise ValueError("unmatched graph inputs")
        a, b = np.argmax(raw), np.argmax(z)
        counts["menus"] += 1
        counts["any_signal"] += int(any(shift))
        counts["up"] += sum(v > 0 for v in shift)
        counts["down"] += sum(v < 0 for v in shift)
        if a != b:
            if options[b][0] == 18:
                counts["to_skip"] += 1
            elif options[a][0] == 18:
                counts["from_skip"] += 1
            else:
                counts["between_cards"] += 1
        for logits, k in [(raw, "off"), (z, "on")]:
            e = np.exp(np.array(logits) - max(logits))
            counts["skip_" + k] += float(
                sum(v for v, o in zip(e, options, strict=True) if o[0] == 18) / e.sum()
            )
    return counts


def ablate():
    def off(key):
        role, s = key
        r, g = play(OUT / MODELS["two"], role, s, STREAM, "sample")
        expected = by_seed[key]
        if any(expected[k] != v for k, v in r.items()):
            raise ValueError("nonreproducible on-graph trace")
        return {
            **play(OUT / MODELS["two"], role, s, STREAM, "sample", graph=False)[0],
            "audit": top_changes(g),
        }

    _, records = read("two")
    ordered = [r for r in records if r["seed"] in SUBSET]
    baseline = [(r["hero"], r["seed"]) for r in ordered]
    by_seed = dict(zip(baseline, ordered, strict=True))
    with ThreadPoolExecutor(4) as pool:
        disabled = list(pool.map(off, baseline))
    out = {}
    for hero in HEROES:
        pairs = [
            (a, b) for a, b in zip(ordered, disabled, strict=True) if a["hero"] == hero
        ]
        if len(pairs) != len(SUBSET) or any(
            (a["seed"], a["hero"]) != (b["seed"], b["hero"]) for a, b in pairs
        ):
            raise ValueError("unmatched seeds")
        diffs = [[a[k] - b[k] for k in ("joy", "floor", "won")] for a, b in pairs]
        d = np.asarray(diffs)
        ix = (
            np.random.default_rng(26041).integers(64, size=(5000, 2, 64))
            + np.array([0, 64])[None, :, None]
        )
        out[hero] = {
            "runs": len(pairs),
            "top": sum((b["audit"] for _, b in pairs), Counter()),
            "different_drafts": sum(a["picks"] != b["picks"] for a, b in pairs),
            "on_minus_off": np.vstack(
                [d.mean(0), np.quantile(d[ix].mean((1, 2)), [0.025, 0.975], axis=0)]
            ).T.tolist(),
        }
    return out


def main():
    # Only aggregate results go into the public report. Local replay IDs and the
    # run-level manifest remain with the self-play traces.
    from unittest.mock import patch

    import g26_eval

    raw = OUT / "local-metrics.json"
    with patch.object(g26_eval, "RESULT", raw):
        g26_eval.aggregate()
    info = json.loads(raw.read_text())
    for data in info["training"].values():
        data["protocol"].pop("seed")
    RESULT.write_text(encode(info) + "\n")
    res = {
        "changes": verify(),
        "subset": SUBSET,
        "keys": ["joy", "floor", "won"],
        "two": ablate(),
    }
    caps = []
    for arm in MODELS:
        _, records = read(arm)
        for row in records:
            if row["cap"]:
                new, game = play(
                    OUT / MODELS[arm], row["hero"], row["seed"], STREAM, "sample"
                )
                if any(row[k] != v for k, v in new.items()):
                    raise ValueError("cap replay mismatch")
                caps.append(game["cap"][0])
    res["caps"] = Counter(caps)
    for arm, r in info["training"].items():
        if (
            arm == "win"
            and sum(s["wins"] for s in r["updates"]) == 0
            and res["changes"]["win"]
        ):
            raise ValueError("zero rewards changed model")
        res[arm + "_signal"] = [
            {
                "wins": sum(v["wins"] for v in selected),
                "informative": sum(v["informative_pairs"] for v in selected),
                "maxerr": max(v.get("logit_error", 0.0) for v in selected),
            }
            for selected in [r["updates"][:16], r["updates"][16:]]
        ]
    Path("results/graph26-audit.json").write_text(encode(res) + "\n")


if __name__ == "__main__":
    main()
