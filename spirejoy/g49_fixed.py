"""Single-decision interventions with common independent suffixes."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g33_fixed import prob
from g45_train import bias
from g48_fixed import summarize
from g48_train import utility
from g49_check import changes
from g49_train import read, reward


def measure(r, p, base, part):
    v = np.asarray(r["returns"], float).mean(0)
    y = utility(r, "long").mean(0)
    d = p - base
    out = {
        "tv": abs(d).sum() / 2,
        "top": float(p.argmax() != base.argmax()),
        "joy": d @ v[:, 1],
        "progress": d @ y,
        "acts": d @ v[:, 3],
        "fights": d @ v[:, 2],
        "win": d @ v[:, 0],
    }
    if r["dtype"] == 1:
        out.update(clear=d @ v[:, 4], battle=d @ v[:, 5], damage=d @ v[:, 6])
    else:
        take = r["cls_kind"] == 17
        if take.any():
            out["take"] = d[take].sum()
            out["rank"] = float(p[take].argmax() != base[take].argmax())
    q = reward(r, part)
    gap = q[:, :, None] - q[:, None, :]
    match = (gap > 1e-9).all(0)
    dz = np.log(p.clip(1e-300)) - np.log(base.clip(1e-300))
    diff = dz[:, None] - dz[None, :]
    rate = (
        ((diff > 1e-8) + 0.5 * (abs(diff) <= 1e-8))[match].mean()
        if match.any()
        else None
    )
    return out, rate


def suite(rows, keys):
    groups = defaultdict(list)
    ranks = defaultdict(list)
    for kind in (1, 10):
        block = [r for r in rows if r["dtype"] == kind]
        pred = {}
        for key in keys:
            if key in ("mute", "times4", "times16", "times64") and kind == 1:
                continue
            part = "joint" if key in ("mute", "times4", "times16", "times64") else key
            scale = {"mute": 0.0, "times4": 4.0, "times16": 16.0, "times64": 64.0}.get(
                key, 1.0
            )
            pred[key] = changes(block, part, scale)
        for i, r in enumerate(block):
            z = np.array(r["logits"], float)
            label = "draft" if kind == 10 else "turn"
            act = "early" if r["act"] == 1 else "late"
            case = r["case"]
            ref = prob(z)
            for key, all_d in pred.items():
                phase = key if key in ("joy", "strict") else "assisted"
                out, rate = measure(r, prob(z + all_d[i]), ref, phase)
                for subset in ("both", r["hero"]):
                    section = f"{key}-{subset}-{act}-{label}"
                    groups[section].append((case, out))
                    if rate is not None:
                        ranks[section].append((case, {"agreement": float(rate)}))
            if kind == 10 and "mute" in pred:
                take = r["cls_kind"] == 17
                if not take.any() or np.ptp(bias(r)[take]) <= 1e-6:
                    continue
                zero = prob(z + pred["mute"][i])
                for key in ("joint", "times4", "times16", "times64"):
                    p = prob(z + pred[key][i])
                    out, _ = measure(r, p, zero, "assisted")
                    out["graph"] = (
                        p[take] / p[take].sum() - zero[take] / zero[take].sum()
                    ) @ bias(r)[take]
                    groups["kg-" + key + "-" + r["hero"]].append((case, out))
    return {
        k: {**summarize(group), "concordance": summarize(ranks[k])}
        for k, group in groups.items()
    }


def main():
    torch.set_num_threads(1)
    res = {}
    for tag in ("train", "panel"):
        rows, info = read(tag)
        tests = (
            ("joint",)
            if tag == "train"
            else (
                "joint",
                "early",
                "joy",
                "strict",
                "mute",
                "times4",
                "times16",
                "times64",
            )
        )
        res[tag] = {"source": info, "stats": suite(rows, tests)}
    Path("results/graph49-fixed.json").write_text(encode(res) + "\n")


if __name__ == "__main__":
    main()
