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
from g69_policy import policy
from g70_panel import distribution
from g71_play import ARMS, PRE, folder, settings, stamp
from v8_collect import digest


def validate(k, net):
    cfg = ARMS[k]
    net.edges.mul_(cfg.graph)
    groups = {"combat": [], "other": [], "draft": []}
    for h in HEROES:
        for s in range(182900000, 182900006):
            for tag, r in sample(k, h, s, run=settings):
                groups[tag].append(r)
    return {
        "actor": stamp(k),
        "groups": {
            name: check(lambda b, e: policy(net, b, e, "split")[0], rs)
            for name, rs in groups.items()
        },
    }


def break_down(before, after, take, outcomes):
    """Symmetric two-factor decomposition of a one-menu value change."""
    t0, t1 = before[take].sum(), after[take].sum()
    if min(t0, t1) <= 0 or np.count_nonzero(~take) != 1:
        raise ValueError("missing conditional distribution")
    values = outcomes.mean(axis=0)
    a, b = (v[take] @ values[take] / t for v, t in ((before, t0), (after, t1)))
    gate = (t1 - t0) * ((a + b) / 2 - values[~take][0])
    rank = (t1 + t0) / 2 * (b - a)
    if not np.allclose(gate + rank, (after - before) @ values, atol=1e-7, rtol=0):
        raise ValueError("mismatched total")
    return {
        f"{source}_{metric}": float(arr[i])
        for source, arr in (("gate", gate), ("rank", rank), ("total", gate + rank))
        for i, metric in ((1, "joy"), (4, "three"), (5, "boss"))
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
        before = distribution(z["base"], bias, take, 0.35)
        pre_cards = soft((z["base"][take] + bias[take]) / 0.35)
        fine_cards = soft((z["full"][take] + bias[take]) / 0.35)
        m = {
            **break_down(before, q, take, r["returns"]),
            "initial_skip": float(before[~take][0]),
            "skip_change": float(q[~take][0] - before[~take][0]),
            "card_tv": float(np.abs(pre_cards - fine_cards).sum() / 2),
            "card_top": float(pre_cards.argmax() != fine_cards.argmax()),
            "stop": float(q[~take][0]),
            "gain": bool((gap > 0).all()),
            "lose": bool((gap < 0).all()),
            "active": bool(np.ptp(bias[take]) > 1e-6),
        }
        if m["active"]:
            highest = bias[take] == max(bias[take])
            mass = {k: float(soft(v[take] / 0.35)[highest].sum()) for k, v in z.items()}
            # Remove the direct graph adjustment before comparing learned preferences.
            alt = distribution(z["terminal"], 0, take, 0.35)
            conditional = soft(z["full"][take] / 0.35)
            terminal = soft(z["terminal"][take] / 0.35)
            pre_diff = mass["base"] - mass["prebare"]
            final_diff = mass["full"] - mass["bare"]
            m.update(
                flip=float(q[take].argmax() != o[take].argmax()),
                immediate=float(
                    soft((z["full"] + bias)[take] / 0.35)[highest].sum() - mass["full"]
                ),
                inherited=pre_diff,
                retained=final_diff,
                raw_disagreement=float(not highest[conditional.argmax()]),
                raw_top_vs_uniform=mass["full"] - float(highest.mean()),
                window_minus_terminal=mass["full"] - mass["terminal"],
                window_skip_change=float(o[~take][0] - alt[~take][0]),
                window_tv=float(np.abs(conditional - terminal).sum() / 2),
                window_flip=float(conditional.argmax() != terminal.argmax()),
                change=final_diff - pre_diff,
                post_minus_pre=mass["full"] - mass["base"],
                terminal_minus_pre=mass["terminal"] - mass["base"],
            )
        data.append(m)
    out = {
        "n": len(items),
        "value_change": {
            k: paired([r[k] for r in data])
            for k in (data[0] if data else [])
            if k.startswith(("gate_", "rank_", "total_"))
        },
        "drift": {
            key: paired([r[key] for r in data]) if data else None
            for key in ("initial_skip", "stop", "skip_change", "card_tv", "card_top")
        },
    }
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
                        "raw_disagreement",
                        "raw_top_vs_uniform",
                        "window_minus_terminal",
                        "window_skip_change",
                        "window_tv",
                        "window_flip",
                        "change",
                        "post_minus_pre",
                        "terminal_minus_pre",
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
    models = {k: load(folder(ARMS[k])) for k in ("full", "base", "bare", "terminal")}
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
    Path("results/graph71-audit.json").write_text(encode(evidence) + "\n")


if __name__ == "__main__":
    main()
