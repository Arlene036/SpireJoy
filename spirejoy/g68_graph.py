"""Is the prior changing card rank or inflating the chance of taking anything?

Re-evaluate on common held menus. Only the candidate decision is varied.
No graph counterfactual is used by training or the advisor.
"""

from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g55_bank import FIELDS
from g57_context import soft
from g65_panel import paired
from v8_collect import digest


def decompose(z, b, take, returns):
    if take.all() or not take.any() or np.any(b[~take]) or soft(z)[take].sum() <= 0:
        raise ValueError("need an unmodified skip and at least one card")
    original = soft(z)
    adjusted = soft(z + b)
    ranked = original.copy()
    ranked[take] = original[take].sum() * soft((z + b)[take])
    if not np.allclose([ranked.sum(), ranked[~take].sum()], [1, original[~take].sum()]):
        raise ValueError("incorrect take mass")
    rewards = returns.mean(axis=0)
    if rewards.shape != (len(z), len(FIELDS)):
        raise ValueError("wrong payoff shape")
    q = rewards[:, :2].mean(1)
    row = {
        "take_shift": float(sum(adjusted[take] - original[take])),
        "rank_tv": float(np.abs(ranked - original).sum() / 2),
        "gate_tv": float(np.abs(adjusted - ranked).sum() / 2),
        "rank_reward": float((ranked - original) @ q),
        "gate_reward": float((adjusted - ranked) @ q),
        "total_reward": float((adjusted - original) @ q),
        "rank_first": float((ranked - original) @ rewards[:, 2]),
        "gate_first": float((adjusted - ranked) @ rewards[:, 2]),
    }
    if not np.isclose(row["gate_reward"] + row["rank_reward"], row["total_reward"]):
        raise ValueError("non-additive decomposition")
    return row


def main():
    import torch

    from g53_audit import infer
    from g62_panel import rows
    from g68_audit import load
    from g68_play import ARMS, folder

    torch.set_num_threads(1)
    items = [
        r
        for r in rows("hold")
        if r["kind"] in ("draft", "late")
        and np.count_nonzero(r["cls_kind"] == 18) == 1
        and np.all(np.isin(r["cls_kind"], (17, 18)))
    ]
    out = {
        "panel": digest(Path("runs/g62/hold/complete.json")),
        "code": digest(Path(__file__)),
        "models": {},
    }
    for k in ("base", "full"):
        d = folder(ARMS[k])
        net = load(d)
        v = infer(net, items, "off")
        out["models"][k] = digest(d / "scratch.pt")
        out[k] = {}
        for h in HEROES:
            for phase in ("draft", "late"):
                for scale in (1, 4):
                    probes = [
                        decompose(
                            z.astype(float),
                            np.asarray(r["edge"]) @ net.edges.detach().numpy() * scale,
                            r["cls_kind"] == 17,
                            r["returns"],
                        )
                        for r, z in zip(items, v, strict=True)
                        if r["kind"] == phase and r["hero"] == h
                    ]
                    out[k][f"{h}-{phase}-{scale}"] = {
                        "n": len(probes),
                        **{m: paired([p[m] for p in probes]) for m in probes[0]},
                    }
    Path("results/graph68-graph.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
