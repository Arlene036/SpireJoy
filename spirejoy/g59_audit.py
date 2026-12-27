"""One-decision interventions on unseen menus. Rows from each stratum stay separate."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g52_audit import ci
from g53_audit import infer
from g55_bank import FIELDS
from g56_audit import align, pair, transfer
from g56_train import policy
from g57_audit import abstain, agreement
from g57_context import soft
from g58_attribute import split
from g59_bank import rows
from g59_play import ARMS, adapter, folder
from g59_policy import BASE, info
from v8_collect import digest

DRAFT = ("single", "early", "full")
PPO = ("win", "strict", "course", "sustain")


def model(k):
    cfg = ARMS[k]
    home = BASE / cfg.draft if cfg.draft else folder(cfg)
    net = policy()
    net.load_state_dict(torch.load(home / "scratch.pt", weights_only=True))
    if cfg.draft:
        parent = model("base")
        changed = [
            n
            for n, t in net.state_dict().items()
            if not torch.equal(t, parent.state_dict()[n])
        ]
        if changed != adapter(cfg.draft)["changed"]:
            raise ValueError("unexpected changed tensors")
    return net.eval()


def effects(data, left, right):
    out = pair(data, left, right)
    parts = []
    for r, a, b in zip(data, left, right, strict=True):
        kind = r["cls_kind"]
        if (
            (kind == 18).sum() == 1
            and (kind == 17).any()
            and np.isin(kind, [17, 18]).all()
        ):
            parts.append(split(kind == 18, a, b, r["returns"].mean(0)))
    if parts:
        out["decomposition"] = {
            "n": len(parts),
            **{
                f: {
                    name: ci(x)
                    for name, x in zip(
                        ("total", "skip", "ranking"),
                        np.asarray(parts)[:, :, FIELDS.index(f)].T,
                        strict=True,
                    )
                }
                for f in ("clear1", "joy", "boss")
            },
        }
    return out


def audit(data, models):
    cb = bool(data[0]["is_combat"])
    bare = {
        k: [v.astype(float) for v in infer(net, data, "off")]
        for k, net in models.items()
        if not cb or k not in DRAFT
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
        comparisons.extend([("full", "single"), ("full", "early")])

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
        "skip": None if cb else abstain(data, z["base"]),
        "policies": {k: stats(v) for k, v in z.items()},
        "paired": {a + "-" + b: effects(data, z[a], z[b]) for a, b in comparisons},
    }


def main(quick=False):
    torch.set_num_threads(1)
    test = list(rows("hold"))
    fit = list(rows("train"))
    models = {k: model(k) for k in ("base", *DRAFT, *([] if quick else PPO))}
    out = {
        "code": digest(Path(__file__)),
        "weights": {} if quick else {k: info(ARMS[k].arm)["tensors"] for k in PPO},
        "adapters": {k: adapter(ARMS[k].draft) for k in DRAFT},
        "panel": digest(BASE / "hold/complete.json"),
        "fit": {
            f: {"menus": len(rs), "branches": sum(r["n_classes"] * 2 for r in rs)}
            for f in ("draft", "late")
            for rs in [[r for r in fit if r["kind"] == f]]
        },
    }
    for h in HEROES:
        out[h] = {}
        for kind in ("draft", "late", "combat"):
            cell = audit(
                [r for r in test if r["hero"] == h and r["kind"] == kind], models
            )
            out[h][kind] = cell
            print(h, kind, cell["menus"], cell["error"], flush=True)
    target = BASE / "quick.json" if quick else Path("results/graph59-audit.json")
    target.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
