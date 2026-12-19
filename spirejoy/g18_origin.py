"""Separate inherited score gaps from changes induced by the final round of training.

No rewards or training samples. The matched pair and the comparison set are fixed
by the parent scores and graph support before inspecting any of the three fits.
"""

import json
from pathlib import Path

import numpy as np

from g15_model import signal
from g18_collect import OUT, ROLES, START, WEIGHT, write


def contrast(parent, mapped, support):
    i = int(parent.argmax())
    if not mapped[i]:
        return "outside", None
    top = mapped & (support >= support[mapped].max() - 1e-7)
    if top[i]:
        return ("inactive" if support[i] <= 1e-7 else "agrees"), None
    j = int(np.where(top, parent, -np.inf).argmax())
    return "conflict", (i, j, top)


def components(before, base, learned, full, u, mapped, pair):
    i, j, top = pair

    def gap(a):
        return float(a[j] - a[i])

    inherited = gap(before)
    update = gap(base) - inherited
    residual = gap(learned) - gap(base)
    direct = WEIGHT * gap(u)
    if (
        abs(gap(full) - (inherited + update + residual + direct)) > 1e-4
        or abs(residual) > 3.0001
    ):
        raise ValueError("inconsistent score decomposition")
    # Upper bound for ANY best-supported card relative to the parent's winner.
    # All top cards get the same direct adjustment. Residual has a range of 3.
    after_prior = float(base[top].max() - base[i] + direct)
    can_route = mapped[base.argmax()]
    if not can_route and top[full.argmax()]:
        raise ValueError("unsupported movement across an action boundary")
    return {
        "inherited": inherited,
        "update": update,
        "learned": residual,
        "direct": direct,
        "final": gap(full),
        "raw_toward": update > 1e-5,
        "raw_away": update < -1e-5,
        "residual_toward": residual > 1e-5,
        "residual_away": residual < -1e-5,
        "prior_overcomes_parent": inherited + direct > 0,
        "pre_unreachable": inherited + direct < -3.0001,
        "post_unreachable": after_prior < -3.0001,
        "policy_boundary": not can_route,
        "top_raw": top[base.argmax()],
        "top_full": top[full.argmax()],
    }


def report(items):
    out = {"menus": len(items)}
    if items:
        for key in items[0]:
            v = np.asarray([r[key] for r in items])
            out[key] = (
                int(v.sum())
                if v.dtype == bool
                else {"mean": float(v.mean()), "median": float(np.median(v))}
            )
    return out


def main():
    from collections import Counter

    import torch

    from g7_probe import network
    from g15_probe import choices, inputs
    from g18_run import ACTORS, MAIN, relation
    from kg_panel import fixed
    from loom_net import forward

    torch.set_num_threads(2)
    panel = list(fixed())
    menus = [(deck, r["opts"], r["act"]) for _, _, _, r, deck, _ in panel]
    data = inputs([(r, k) for _, _, _, r, _, k in panel], menus)
    raw, mask, u = ({} for _ in range(3))
    net = network(START)[0]
    with torch.no_grad():
        for b in data[0]:
            scores = forward(net, b)[0] * b["temp"][:, None]
            for idx, z, m, g in zip(
                b["ids"], scores, b["mapped"], b["graph"], strict=True
            ):
                raw[idx], mask[idx], u[idx] = (
                    z[:4].double().numpy(),
                    m[:4].numpy(),
                    signal(g[:4].double().numpy()),
                )
    pairs = {}
    totals = {h: Counter() for h in ROLES}
    for idx, (h, *_) in enumerate(panel):
        kind, pair = contrast(raw[idx], mask[idx], u[idx])
        totals[h][kind] += 1
        if pair:
            pairs[idx] = (h, pair)
    out = {"scope": totals, "models": {}}
    with np.load(OUT / "fixed.npz") as saved:
        for k in MAIN:
            spec = relation(k)
            scores = choices(data, k, ["off", "full"], actors=ACTORS, relation=spec)
            learned = choices(
                data, k, ["full"], actors=ACTORS, relation={**spec, "lambda": 0.0}
            )["full"]
            for mode, tag in [
                ("full", k),
                ("off", {"guide": "off", "stale": "staleOff"}.get(k)),
            ]:
                if tag:
                    np.testing.assert_allclose(
                        np.stack(scores[mode]), saved[tag], atol=0.0001, rtol=0
                    )
            results = {h: [] for h in ROLES}
            for idx, (h, pair) in pairs.items():
                results[h].append(
                    components(
                        raw[idx],
                        scores["off"][idx],
                        learned[idx],
                        scores["full"][idx],
                        u[idx],
                        mask[idx],
                        pair,
                    )
                )
            out["models"][k] = {
                h: report(v)
                for h, v in {
                    **results,
                    "all": [item for records in results.values() for item in records],
                }.items()
            }
    print(json.dumps(out["scope"]), out["models"]["guide"]["all"])
    write(Path("results/graph18-origin.json"), out)


if __name__ == "__main__":
    main()
