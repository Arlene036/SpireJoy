"""One-decision interventions on unseen menus. Rows from each stratum stay separate."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g52_audit import ci
from g53_audit import infer
from g56_audit import align, transfer
from g57_audit import abstain, agreement
from g57_context import soft
from g59_audit import effects
from g60_audit import evidence
from g60_rows import policy
from g61_stages import FOLDERS
from g62_panel import rows
from g62_policy import BASE
from g65_play import ARMS, folder
from g65_policy import info
from v8_collect import digest

PPO = ("win", "full", "mixed", "bare")


def model(k, use_temperature=False):
    cfg = ARMS[k]
    net = policy(cfg.mode if use_temperature else "unit")
    net.load_state_dict(torch.load(folder(cfg) / "scratch.pt", weights_only=True))
    return net.eval()


def rare(data, z):
    """Repeatability and out-of-training probability mass, clustered by menu."""
    keys = ("base", "win", "bare", "mixed", "full")
    tally = Counter()
    values = []
    for i, row in enumerate(data):
        p = {k: soft(z[k][i]) for k in keys}
        q = row["returns"][:, :, :2].mean(2)
        positive = q > q.mean(axis=1, keepdims=True) + 1e-8
        low = p["base"] < 0.01
        steady = low & positive.all(0)
        tally.update(
            menus=1,
            options=len(low),
            rare=int(low.sum()),
            confirmed=int(steady.sum()),
            first=int((low & positive[0]).sum()),
            second=int((low & positive[1]).sum()),
        )
        if steady.any():
            values.append([float(p[k][steady].sum()) for k in keys])
    if not values:
        return {"counts": tally, "eligible": 0}
    a = np.array(values)
    return {
        "counts": tally,
        "eligible": len(a),
        "mass": {k: ci(v) for k, v in zip(keys, a.T, strict=True)},
        "full-mixed": ci(a[:, 4] - a[:, 3]),
        "full-bare": ci(a[:, 4] - a[:, 2]),
    }


def audit(data, models):
    cb = bool(data[0]["is_combat"])
    bare = {
        k: [v.astype(float) for v in infer(net, data, "off")]
        for k, net in models.items()
    }
    signal = (
        [x["bonus"].astype(float) for x in data]
        if cb
        else [
            np.asarray(r["edge"]) @ models["base"].edges.detach().numpy() for r in data
        ]
    )
    z = {
        k: [a + b if cb or k != "bare" else a for a, b in zip(seq, signal, strict=True)]
        for k, seq in bare.items()
    }
    ref = policy()
    ref.load_state_dict(torch.load(FOLDERS["strict"] / "scratch.pt", weights_only=True))
    reference = infer(ref.eval(), data, "base")
    error = max(
        float(abs(a - b["logits"]).max()) for a, b in zip(reference, data, strict=True)
    )
    if error > 5e-4:
        raise ValueError("counterfactual collector mismatch")
    change = {}
    comparisons = [(k, "base") for k in z if k != "base"]
    for k, values in bare.items():
        z[k + "_off"] = values
        comparisons.append((k, k + "_off"))
        delta = [a - b for a, b in zip(values, bare["base"], strict=True)]
        d = change[k] = {"all": align(data, signal, delta, False)}
        if cb:
            d["teacher"] = agreement(data, signal, values)
        else:
            d["cards"] = align(data, signal, delta, True)
    if not cb:
        for m in ("gain", "rotate"):
            z[m] = [a.astype(float) for a in infer(models["full"], data, m)]
            comparisons.append((m, "full"))
    comparisons.extend(
        [("full", "mixed"), ("full", "bare"), ("full_off", "bare"), ("full", "win")]
    )

    def stats(seq):
        p = [soft(x) for x in seq]
        return {
            "sharp": sum(int(v.max() >= 0.995) for v in p),
            "entropy": np.mean([-v @ np.log(v.clip(1e-15)) for v in p]),
            "skip": np.mean(
                [v[r["cls_kind"] == 18].sum() for r, v in zip(data, p, strict=True)]
            )
            if not cb
            else None,
        }

    return {
        "error": error,
        "rare": rare(data, z),
        "menus": len(data),
        "acts": Counter(str(r["menu_act"]) for r in data),
        "branches": sum(r["returns"].shape[1] * 2 for r in data),
        "transfer": transfer(data),
        "alignment": change,
        "evidence": evidence(data, signal, bare, not cb),
        "skip": None if cb else abstain(data, z["base"]),
        "policies": {k: stats(v) for k, v in z.items()},
        "paired": {a + "-" + b: effects(data, z[a], z[b]) for a, b in comparisons},
    }


def main():
    torch.set_num_threads(1)
    test = list(rows("hold"))

    models = {k: model(k) for k in ("base", *PPO)}
    out = {
        "code": digest(Path(__file__)),
        "weights": {k: info(ARMS[k].arm)["tensors"] for k in PPO},
        "panel": digest(BASE / "hold/complete.json"),
    }
    for h in HEROES:
        out[h] = {}
        for kind in ("draft", "late"):
            cell = audit(
                [r for r in test if r["hero"] == h and r["kind"] == kind], models
            )
            out[h][kind] = cell
            print(h, kind, cell["menus"], cell["error"], flush=True)
    target = Path("results/graph65-audit.json")
    target.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
