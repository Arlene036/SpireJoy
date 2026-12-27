"""Post-test: when a drafted component is still owned, was support offered and taken?"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g57_context import GRAPH, SUPPORT, soft
from g68_eval import file, read
from v8_collect import digest


def measure(run, vocab, roles, panel, temperature=1.0):
    """Count each subsequent menu once per component, even with duplicate targets."""
    owned = set()
    rows = []
    for (_, floor, offer, chosen, i), (j, deck, b, z, _, joint) in zip(
        run["picks"], run["context57"], strict=True
    ):
        if i != j or not (len(z) == len(offer) == len(b) == len(joint)):
            raise ValueError("misaligned menus")
        raw = np.array(z)
        bias = np.array(b)
        if not np.allclose(raw + bias, joint, atol=2e-6):
            raise ValueError("logits do not reproduce sampling")
        present = {name.removesuffix("_CARD") for name in deck}
        owned.intersection_update(present)
        names = [
            vocab[c][1].removesuffix("_CARD") if kind == 17 else None
            for kind, c in offer
        ]
        for source in sorted(owned):
            group = roles[panel[source]]
            target = np.array([name in group and name != source for name in names])
            if not target.any():
                continue
            rows.append(
                {
                    "opening": run["opening"],
                    "step": i,
                    "floor": floor,
                    "source": source,
                    "options": [
                        name or f"action-{kind}"
                        for name, (kind, _) in zip(names, offer, strict=True)
                    ],
                    "choice": chosen,
                    "targets": np.flatnonzero(target).tolist(),
                    "selected": bool(target[chosen]),
                    "mass": [
                        float(soft((raw + scale * bias) / temperature)[target].sum())
                        for scale in (0, 1, 4)
                    ],
                    "highest": bool(target[np.argmax(joint)]),
                    "any_bonus": bool(bias[target].max() > 0),
                }
            )
        if names[chosen] in panel:
            owned.add(names[chosen])
    return rows


def totals(rows):
    counts = Counter(row["source"] for row in rows)
    out = {}
    for key in sorted(counts):
        items = [r for r in rows if r["source"] == key]
        out[key] = {
            "n": len(items),
            "runs": len({r["opening"] for r in items}),
            "expected": np.array([r["mass"] for r in items]).sum(axis=0).tolist(),
            **{
                k: sum(r[k] for r in items)
                for k in ("selected", "highest", "any_bonus")
            },
        }
    return out


def main():
    roles = json.loads(GRAPH.read_text())["roles"]
    vocab = load_vocab()
    games = read("full")
    out = {
        "source": digest(Path(__file__)),
        "input": digest(file("full")),
        "roles": SUPPORT,
        "graph": digest(GRAPH),
        "scales": [0, 1, 4],
        "heroes": {},
    }
    for h, runs in games.items():
        rows = [m for r in runs for m in measure(r, vocab, roles, SUPPORT)]
        out["heroes"][h] = {"summary": totals(rows), "rows": rows}
    Path("results/graph68-support.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
