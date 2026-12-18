"""Measure effective intervention after mixing on held menus. No outcome labels."""

from pathlib import Path

import numpy as np

from g7_probe import network
from g9_collect import ROLES, write
from g12_model import logits, route
from g12_probe import inputs
from g12_run import ARMS, OUT, config
from kg_panel import fixed


def summarize(raw, z, adapted, active, multiplier):
    best = raw.argmax(1)
    high = np.sort(raw, axis=1)[:, -1] - np.sort(raw, axis=1)[:, -2] >= 3
    effect = adapted.argmax(1) != best
    coeff = multiplier[active]
    pre = np.ptp(z - raw, axis=1)
    post = np.ptp(adapted - raw, axis=1)
    return {
        "menus": len(raw),
        "supported": int(active.sum()),
        "multiplier": np.quantile(coeff, [0.1, 0.5, 0.9]).tolist(),
        "damped": int((coeff < 1 - 1e-6).sum()),
        "boosted": int((coeff > 1 + 1e-6).sum()),
        "mean_logit_span_before": float(pre.mean()),
        "mean_logit_span_after": float(post.mean()),
        "before": int((z.argmax(1) != best).sum()),
        "after": int(effect.sum()),
        "high": int(high.sum()),
        "high_changed": int((effect & high).sum()),
        "switch_to_skip": int((effect & (adapted.argmax(1) == 3)).sum()),
        "switch_to_card": int((effect & (best == 3)).sum()),
    }


def sweep():
    import torch

    from loom_net import forward

    rows = list(fixed())
    meta = [(r, prior) for _, _, _, r, _, prior in rows]
    menus = [(deck, r["opts"], r["act"]) for _, _, _, r, deck, _ in rows]
    parts, _ = inputs(meta, menus)
    net, w = network(ARMS["joint"])
    head = config("joint")
    gate, edge, mixer = (torch.tensor(head[key]) for key in ("gate", "edge", "mixer"))
    saved = np.load(OUT / "fixed.npz")
    summary = {h: {} for h in ROLES}
    for ratio in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        values = np.empty((5, len(rows), 4))
        seen = np.zeros(len(rows))
        for b in parts:
            r = route(
                net,
                b,
                w,
                gate,
                head["scale"] * ratio,
                edge,
                head["gain"] * ratio,
                mixer,
            )
            t = b["temp"][:, None]
            raw = forward(net, b)[0]
            z = forward(net, r)[0]
            adjusted, (alpha, _) = logits(net, r, raw)
            seen[b["ids"]] += 1
            values[:, b["ids"]] = torch.stack(
                [t * raw, t * z, t * adjusted, b["graph"].ne(0).any(-1), 1 + alpha]
            ).numpy()
        if not np.all(seen == 1):
            raise ValueError("incomplete panel")
        np.testing.assert_allclose(values[0], saved["off"], atol=1e-4, rtol=1e-5)
        if ratio in (1.0, 2.0):
            np.testing.assert_allclose(
                values[2],
                saved["joint" if ratio == 1 else "double"],
                atol=1e-4,
                rtol=1e-5,
            )
        for hero in ROLES:
            raw, z, adj, active, factor = values[:, [r[0] == hero for r in rows]]
            summary[hero][str(ratio)] = summarize(
                raw, z, adj, active.astype(bool), factor
            )
    write(Path("results/graph12-dose.json"), summary)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    with torch.no_grad():
        sweep()
