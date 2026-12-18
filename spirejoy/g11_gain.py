"""Scale both graph inputs on fixed menus and test the first choice on fresh policy streams."""

from collections import Counter
from pathlib import Path

import numpy as np

from g6_probe import complete, conditional
from g7_probe import prepare, scores
from g9_collect import ROLES, write
from g10_edges import adapt, bind
from g11_probe import attach_model
from g11_run import OUT, policy
from g11_support import repeated, validate
from kg_monitor import contexts
from kg_panel import fixed

FACTORS = (0.0, 0.5, 1.0, 1.5, 2.0)
DEST = Path("results/graph11-gain.json")


def sweep(actor, meta, menus):
    import torch

    net, w, scale, _ = attach_model(actor)
    rel = policy(actor)
    edge, gate = torch.tensor(rel["edge"]), torch.tensor(rel["gate"])
    pair = prepare(meta, menus, False)
    bind(net, pair[0], [r for r, _ in meta], menus)

    def scaled(value):
        def change(b, proj, s):
            return adapt(net, b, proj, gate, s, edge, rel["gain"] * value)

        return np.stack(scores(pair, net, w, scale * value, adapt=change))

    return {value: scaled(value) for value in FACTORS}


def compare(base, live, boosted):
    off, one, now = [m.argmax(axis=1) for m in (base, live, boosted)]
    return {
        "n": len(off),
        "vs_off": int((off != now).sum()),
        "vs_one": int((one != now).sum()),
        "skips": int((now == 3).sum()),
        "restored": int(((off == now) & (off != one)).sum()),
    }


def main():
    import torch

    torch.set_num_threads(2)
    meta, ix, pairs = contexts()
    original = list(fixed())
    rows = complete(original, ix, pairs, np.stack([k for _, k in meta]))
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(rows, meta, strict=True)
    ]
    branches = list(repeated())
    out = {}
    for actor in ("joy", "split", "deep"):
        pred = sweep(actor, meta, menus)
        with np.load(OUT / "fixed.npz") as f:
            for gain, key in [
                (0, "off" if actor == "joy" else actor + "off"),
                (1, actor),
            ]:
                np.testing.assert_allclose(
                    pred[gain][: len(original)], f[key], atol=1e-4, rtol=1e-5
                )
        item = out[actor] = {}
        for h in ROLES:
            item[h] = {}
            for v, z in pred.items():
                item[h][str(v)] = {
                    "menu": compare(pred[0][ix[h]], pred[1][ix[h]], z[ix[h]]),
                    "context": conditional(z, pairs[h]),
                }
        # The extra-stream actor has seen the new outcomes, so omit it here.
        if actor == "deep":
            continue
        for n in sorted({len(r[3]) for r in branches}):
            batch = [r for r in branches if len(r[3]) == n]
            choices = sweep(
                actor,
                [(r, np.zeros(n)) for _, r, *_ in batch],
                [m for _, _, m, *_ in batch],
            )
            for j, (h, _, _, _, y) in enumerate(batch):
                picks = {str(v): int(z[j].argmax()) for v, z in choices.items()}
                for k, c in validate(y, picks["1.0"], picks).items():
                    item[h][k].setdefault("replay", Counter()).update(c)
        print(
            actor,
            {v: [item[h][str(v)]["replay"]["changed"] for h in ROLES] for v in FACTORS},
            flush=True,
        )
    write(DEST, out)


if __name__ == "__main__":
    main()
