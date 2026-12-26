"""A frozen policy on the same menus. Permute relational features across cards only."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode, identity
from g26_model import batch
from g33_fixed import interval, prob
from g34_menus import read_row
from g39_design import OUT, STEPS
from g39_menus import ROOT, lock
from g39_model import Context


def rotate(edges, cards, amount):
    # Keep skip and any non-card option in place.
    out = edges.clone()
    out[cards] = edges[cards].roll(amount, 0)
    return out


def prices(menu):
    trial = np.array(menu["values"])[1:]
    if trial.shape != (4, menu["n"], 7):
        raise ValueError("unpaired continuations")
    mean = trial.mean(0)
    return np.column_stack((mean[:, 2], mean[:, 3], mean[:, 6]))


def describe(active, alternative, q):
    return [
        int(active.argmax() != alternative.argmax()),
        np.abs(active - alternative).sum() / 2,
        *((active - alternative) @ q),
    ]


@torch.no_grad()
def probe(net, menus):
    stats = []
    for m in menus:
        b, e, _, _ = batch([read_row(m, root=ROOT)])
        cards = [i for i, (kind, _) in enumerate(m["opts"]) if kind == 17]
        if len(cards) < 2 or (e[0, cards] == e[0, cards[0]]).all():
            continue
        prices_here = prices(m)
        z = net(b, e)
        fixed = e @ net.edges
        active = prob(z[0].double().numpy())
        raw = net(b, torch.zeros_like(e))
        signals = []
        for n in range(1, len(cards)):
            rotated = rotate(e[0], cards, n)[None]
            other = net(b, rotated)
            offset = rotated @ net.edges
            signals.append(
                np.array(
                    [
                        describe(active, prob(v[0].double().numpy()), prices_here)
                        for v in (other, other - offset + fixed, z - fixed + offset)
                    ]
                )
            )
        card_gap = fixed[0, cards].numpy()
        residual = (z - raw - fixed)[0, cards].numpy()
        a = card_gap - card_gap.mean()
        c = residual - residual.mean()
        stats.append(
            (np.mean(signals, axis=0), float(a @ c), float(a @ a), float(c @ c))
        )
    if not stats:
        raise ValueError("no differentiated menus")
    x, inner, scale, rscale = zip(*stats, strict=True)
    data = np.asarray(x)
    return {
        "differentiated": len(x),
        "slope_on_fixed": sum(inner) / sum(scale) if sum(scale) else None,
        "norm_ratio": (sum(rscale) / sum(scale)) ** 0.5 if sum(scale) else None,
        "swaps_mean_fractional": True,
        "interventions": {
            name: {
                metric: interval(data[:, i, j])
                for j, metric in enumerate(("argmax", "tv", "joy", "act1", "floor"))
            }
            for i, name in enumerate(("both", "learned_only", "direct_only"))
        },
    }


def main(step):
    torch.set_num_threads(1)
    folder = OUT / "tokens" / f"step{step}"
    if step not in (64, STEPS):
        raise ValueError("not a scheduled checkpoint")
    panel = json.loads((OUT / "panel.json").read_text())
    if any(panel[k] != v for k, v in lock().items()):
        raise ValueError("changed panel")
    net = Context(True)
    net.load_state_dict(
        torch.load(folder / "scratch.pt", map_location="cpu", weights_only=True)
    )
    data = {"step": step, "model": identity(folder), "lock": lock()}
    for h in HEROES:
        data[h] = probe(net.eval(), panel[h])
        print(h, data[h]["differentiated"], data[h]["slope_on_fixed"])
    Path(f"results/graph39-shuffle{step}.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
