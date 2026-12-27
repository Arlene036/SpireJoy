"""Offline parity, matched conditional graph effects, and stopping behavior."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g27_graph import COEFS
from g53_audit import infer
from g57_context import soft
from g57_validate import check
from g62_panel import rows
from g65_panel import paired
from g65_validate import sample
from g68_audit import load
from g69_panel import distribution
from g69_play import ARMS, PRE, folder, settings, stamp
from g69_policy import policy
from v8_collect import digest


def validate(k, net):
    cfg = ARMS[k]
    net.edges.mul_(cfg.graph)
    groups = {"combat": [], "other": [], "draft": []}
    for h in HEROES:
        for s in range(178900000, 178900006):
            for tag, r in sample(k, h, s, run=settings):
                groups[tag].append(r)
    return {
        "actor": stamp(k),
        "groups": {
            name: check(lambda b, e: policy(net, b, e, cfg.horizon)[0], rs)
            for name, rs in groups.items()
        },
    }


def study(items, models):
    raw = {k: infer(m, items, "off") for k, m in models.items()}
    data = []
    for i, r in enumerate(items):
        take = r["cls_kind"] == 17
        bias = np.asarray(r["edge"]) @ COEFS["strong"]
        z = {k: a[i].astype(float) for k, a in raw.items()}
        val = r["returns"][:, :, :2].mean(-1)
        gap = val[:, ~take][:, 0] - val[:, take].mean(1)
        q = distribution(z["full"], bias, take, 0.35)
        o = distribution(z["full"], 0, take, 0.35)
        if not np.isclose(q[~take], o[~take]).all():
            raise ValueError("changed skip")
        m = {
            "stop": float(q[~take][0]),
            "gain": bool((gap > 0).all()),
            "lose": bool((gap < 0).all()),
            "active": bool(np.ptp(bias[take]) > 1e-6),
        }
        if m["active"]:
            highest = bias[take] == max(bias[take])
            mass = {k: float(soft(v[take] / 0.35)[highest].sum()) for k, v in z.items()}
            # No graph biases in any of these four raw network calls.
            pre_diff = mass["base"] - mass["prebare"]
            final_diff = mass["full"] - mass["bare"]
            m.update(
                flip=float(q[take].argmax() != o[take].argmax()),
                immediate=float(
                    soft((z["full"] + bias)[take] / 0.35)[highest].sum() - mass["full"]
                ),
                inherited=pre_diff,
                retained=final_diff,
                change=final_diff - pre_diff,
                post_minus_pre=mass["full"] - mass["base"],
                free_minus_pre=mass["free"] - mass["base"],
            )
        data.append(m)
    out = {"n": len(items)}
    for k in ("gain", "lose", "active"):
        group = [r for r in data if r[k]]
        out[k] = {
            "n": len(group),
            "skip": paired([r["stop"] for r in group]) if group else None,
        }
        if k == "active" and group:
            out[k].update(
                {
                    j: paired([r[j] for r in group])
                    for j in (
                        "flip",
                        "immediate",
                        "inherited",
                        "retained",
                        "change",
                        "post_minus_pre",
                        "free_minus_pre",
                    )
                }
            )
    return out


def main():
    torch.set_num_threads(1)
    evidence = {
        "source": digest(Path(__file__)),
        "panel": digest(Path("runs/g62/hold/complete.json")),
        "parity": {k: validate(k, load(folder(a))) for k, a in ARMS.items()},
    }
    models = {k: load(folder(ARMS[k])) for k in ("full", "base", "bare", "free")}
    models["prebare"] = load(Path(f"runs/g66/bare/step{PRE}"))
    data = [
        r
        for r in rows("hold")
        if r["kind"] in ("draft", "late")
        and np.count_nonzero(r["cls_kind"] == 18) == 1
        and (r["cls_kind"] == 17).any()
        and np.isin(r["cls_kind"], [17, 18]).all()
    ]
    evidence["fixed"] = {
        h: {
            kind: study(
                [r for r in data if r["hero"] == h and r["kind"] == kind], models
            )
            for kind in ("draft", "late")
        }
        for h in HEROES
    }
    Path("results/graph69-audit.json").write_text(encode(evidence) + "\n")


if __name__ == "__main__":
    main()
