"""Post-test diagnostic only. Compare the graph and learned probabilities on actual offers."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g57_eval import file, read
from v8_collect import digest

# Report strata. Never consulted for training, branch sampling or selection.
SUPPORT = {
    "MASTER_PLANNER": "discard",
    "CORROSIVE_WAVE": "draw",
    "GRAND_FINALE": "draw",
    "THRASH": "burn",
    "STOKE": "exhaustPay",
    "BLOODLETTING": "loss",
    "ENVENOM": "knives",
}
GRAPH = Path("knowledge/graph.json")
KEYS = ("full", "win", "strict", "pre", "course", "distill")


def soft(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def effect(bonus, raw, x, z):
    b, r, m, a = map(np.asarray, (bonus, raw, x, z))
    if not np.allclose(b, 1.2 * m[:, 0] + 0.8 * m[:, 4], atol=2e-6) or not np.allclose(
        a, r + b, atol=2e-6
    ):
        raise ValueError("inconsistent graph score")
    return soft(r), soft(a)


def study(data, vocab, roles):
    counts = defaultdict(Counter)
    menus = defaultdict(Counter)
    for r in data:
        for (act, _, offer, taken, i), (j, deck, bonus, raw, x, z) in zip(
            r["picks"], r["context57"], strict=True
        ):
            if i != j or len(offer) != len(raw):
                raise ValueError("unmatched menus")
            p, q = effect(bonus, raw, x, z)
            skip = np.array([v[0] == 18 for v in offer])
            if skip.any() and not skip.all():
                for group in (
                    "all",
                    f"act_{act}",
                    "edge" if max(bonus) > 0 else "no_edge",
                ):
                    menus[group].update(
                        n=1,
                        skip=int(skip[taken]),
                        p_skip=float(p[skip].sum()),
                        q_skip=float(q[skip].sum()),
                        flipped=int(p.argmax() != q.argmax()),
                        tv=float(abs(q - p).sum() / 2),
                    )
            for idx, (kind, cid) in enumerate(offer):
                if kind != 17:
                    continue
                name = vocab[cid][1].removesuffix("_CARD")
                if name not in SUPPORT:
                    continue
                n = sum(x.removesuffix("_CARD") in roles[SUPPORT[name]] for x in deck)
                for key in (name, name + ("_3plus" if n >= 3 else "_0to2")):
                    counts[key].update(
                        n=1,
                        picked=int(idx == taken),
                        above_zero=int(bonus[idx] > 0),
                        p=float(p[idx]),
                        q=float(q[idx]),
                        copies=n,
                        slots=len(deck),
                    )
    return {"menus": menus, "offers": counts}


def main():
    v = load_vocab()
    groups = json.loads(GRAPH.read_text())["roles"]
    out = {"roles": SUPPORT, "source": digest(GRAPH), "files": {}}
    for k in KEYS:
        out[k] = {h: study(items, v, groups) for h, items in read(k).items()}
        out["files"][k] = digest(file(k))
        print(k, [x["menus"]["all"]["n"] for x in out[k].values()], flush=True)
    Path("results/graph57-context.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
