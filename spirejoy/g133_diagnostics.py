"""Held-menu checks of training pressure, behavior and graph reliance."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import g133_play as play
import g133_train as fit
from g26_eval import encode
from g76_train import read_net
from g120_fit import conflict, estimates
from g128_train import logits, unpack
from g129_objective import targets
from g130_diagnostics import metrics
from v8_collect import digest

ACTORS = ("parent", *play.NAMES)


def tv(a, b):
    return float(0.5 * np.abs(a - b).sum())


def pressure(target, baseline, outcome):
    """How much extra probability is requested on options the parent hardly samples?"""
    y, p = [torch.as_tensor(a)[None] for a in (target, baseline)]
    limited = fit.bounded(y, p.log(), torch.zeros_like(y, dtype=torch.bool))[0].numpy()
    rare = baseline < 0.001
    return {
        "original_shift": tv(target, baseline),
        "limited_shift": tv(limited, baseline),
        "rare_parent": float(baseline[rare].sum()),
        "rare_original": float(target[rare].sum()),
        "rare_limited": float(limited[rare].sum()),
        "target_gain": float((target - baseline) @ outcome),
        "limited_gain": float((limited - baseline) @ outcome),
    }


def inspect(r, dist, scale, late):
    combat = r["tag"] == "combat"
    p = {k: v[: r["n_classes"]] for k, v in dist.items()}
    if not np.allclose(p["parent"], r["prob"], atol=5e-5) or not all(
        np.isclose(v.sum(), 1) for v in p.values()
    ):
        raise ValueError("unmatched parent policy")
    if combat:
        for s in ("", "0"):
            if not np.array_equal(p["fixed" + s], p["parent" + s]):
                raise ValueError("fixed combat changed")
    else:
        for s in ("", "0"):
            if any(not np.array_equal(p[k + s], p["guard" + s]) for k in play.NAMES):
                raise ValueError("unmatched draft policies")
    q = r["q"].mean(0) if late else r["q"]
    outcome = q.mean(0)
    y = targets(q, p["parent"], scale)["joint"]
    row = pressure(y, p["parent"], outcome[:, 1]) if combat else {}
    for k in ACTORS:
        for s in ("", "0"):
            tag = k + s
            b = p["parent" + s]
            row[tag + "/tv"] = tv(p[tag], b)
            for m, v in metrics(p[tag], b, y, outcome, r["cls_kind"] == 3).items():
                row[tag + "/" + m] = v
        row[k + "/search_top"] = int(p[k].argmax() != p[k + "0"].argmax())
    if combat:
        return row, None
    take = r["cls_kind"] == 17
    for k in ("guard0", "guard4"):
        if not np.allclose(p[k][~take], p["guard"][~take], atol=3e-6, rtol=0):
            raise ValueError("skip probability changed")
    for name, a, b in (("graph", "guard", "guard0"), ("boost", "guard4", "guard")):
        row[name + "/value"] = float((p[a] - p[b]) @ outcome[:, 1])
        row[name + "/switch"] = int(p[a].argmax() != p[b].argmax())
    return row, conflict(
        take, p["parent"], p["guard"], p["parent0"], p["guard0"], outcome[:, 1]
    )


def analyze(items, nets, scale, late):
    seen = []
    active = []
    combat = items[0]["tag"] == "combat"
    for i in range(0, len(items), 32):
        block = items[i : i + 32]
        args, _, mask = unpack([r["case"] for r in block])
        dist = {}
        for k, net in nets.items():
            for s, gain in (("", 1), ("0", 0), ("4", 4)):
                if gain == 4 and (combat or k != "guard"):
                    continue
                z = logits(net, *args[:-1], args[-1] * gain, combat)
                dist[k + s] = z.masked_fill(mask, -1e7).double().softmax(1).numpy()
        for j, r in enumerate(block):
            row, edges = inspect(r, {k: v[j] for k, v in dist.items()}, scale, late)
            seen.append(row)
            if edges:
                active.append(edges)
    return {"full": estimates(seen), "active": estimates(active)}


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    trained = json.loads(fit.OUT.read_text())
    nets = {k: read_net(play.folder(play.ARMS[k])) for k in ACTORS}
    doc = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                fit.OUT,
                "g133_diagnostics.py",
                "g130_diagnostics.py",
                "g120_fit.py",
                "g65_panel.py",
                fit.old.bank.mark("hold"),
                fit.old.first.data.mark("hold"),
                *(play.folder(play.ARMS[k]) / "scratch.pt" for k in ACTORS),
            )
        }
    }
    for split, load, rows in (
        ("early", fit.old.first.cache, fit.old.first.data.records("hold")),
        ("late", fit.old.cache, fit.old.bank.records("hold")),
    ):
        errors = Counter()
        data = load(rows, nets["parent"], errors)
        doc[split] = {}
        for key, v in data.items():
            late = split == "late"
            scale = trained["groups"][key]["late" if late else "six"]
            x = analyze(v, nets, scale, late)
            doc[split][key] = x
            stats = x["full"]["metrics"]
            print(
                split,
                key,
                len(v),
                {
                    m: round(stats[m][0], 6)
                    for m in (
                        "guard/value",
                        "guard0/value",
                        "original_shift",
                        "limited_shift",
                        "rare_original",
                    )
                    if m in stats
                },
                flush=True,
            )
        doc[split + "_errors"] = errors
    Path("results/graph133-diagnostics.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
