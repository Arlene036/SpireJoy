"""One-decision interventions on unseen menus. Rows from each stratum stay separate."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g52_audit import ci
from g53_audit import infer
from g55_bank import FIELDS
from g56_audit import align, transfer
from g57_audit import abstain, agreement
from g57_context import soft
from g59_audit import effects
from g60_bank import rows
from g60_pilot import TEMP
from g60_play import ARMS, folder
from g60_policy import BASE, info
from g60_rows import policy
from v8_collect import digest

PPO = ("win", "course", "local", "temp", "full")


def model(k, use_temperature=False):
    cfg = ARMS[k]
    net = policy(cfg.mode if use_temperature else "unit")
    net.load_state_dict(torch.load(folder(cfg) / "scratch.pt", weights_only=True))
    return net.eval()


def evidence(data, signal, bare, cards_only):
    """Contrast graph or planner maxima with the other options. Ties share mass."""
    rows = []
    for i, (r, prior) in enumerate(zip(data, signal, strict=True)):
        mask = r["cls_kind"] == 17 if cards_only else np.ones(len(prior), dtype=bool)
        if mask.sum() < 2 or np.ptp(prior[mask]) < 1e-5:
            continue
        chosen = prior[mask] >= prior[mask].max() - 1e-6
        w = chosen / chosen.sum() - (~chosen) / (~chosen).sum()
        future = r["returns"][:, mask, :]
        diff = np.einsum("i,kif->kf", w, future)
        shift = (soft(bare["full"][i][mask]) - soft(bare["base"][i][mask]))[
            chosen
        ].sum()
        rows.append((diff, shift))
    if not rows:
        return {"n": 0}
    delta = np.stack([a for a, b in rows])
    shifts = np.array([b for a, b in rows])
    out = {
        "n": len(rows),
        "raw_shift": ci(shifts),
        "opposed": int((shifts < -1e-6).sum()),
    }
    for name in ("joy", "clear1", "boss"):
        x = delta[:, :, FIELDS.index(name)]
        out[name] = {
            "delta": ci(x.mean(1)),
            "both_positive": int((x.min(1) > 1e-6).sum()),
            "both_negative": int((x.max(1) < -1e-6).sum()),
        }
    return out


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
        k: [a + b for a, b in zip(seq, signal, strict=True)] for k, seq in bare.items()
    }
    error = max(
        float(abs(a - b["logits"]).max()) for a, b in zip(z["base"], data, strict=True)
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
    scale = TEMP["all"][0 if cb else 1]
    z["mixed"] = [v / scale for v in z["full"]]
    comparisons.extend(
        [
            ("full", "course"),
            ("local", "course"),
            ("temp", "course"),
            ("full", "temp"),
            ("full", "local"),
            ("mixed", "full"),
        ]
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
        for kind in ("draft", "late", "combat", "cb_late"):
            cell = audit(
                [r for r in test if r["hero"] == h and r["kind"] == kind], models
            )
            out[h][kind] = cell
            print(h, kind, cell["menus"], cell["error"], flush=True)
    target = Path("results/graph60-audit.json")
    target.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
