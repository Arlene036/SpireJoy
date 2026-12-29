"""Check the gate against out-of-training, common-outcome stop advantages."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g73_probe import summarize
from g81_gate import predict
from g88_late import ROOT, jobs, manifest
from g88_restraint import contrast
from g89_audit import PANEL_FILE, actor, panel
from g89_play import stamp
from v8_collect import digest

ACTORS = ("base", "binary", "dense", "self", "fade", "full", "off", "boost")


def late(h):
    records = json.loads((ROOT / "index.json").read_text())
    if manifest() != records["inputs"]:
        raise ValueError("unexpected prior panel")
    rows = []
    for (hero, s, tag), job in zip(records["records"], jobs(), strict=True):
        if (hero, s) != job[:2]:
            raise ValueError("unexpected position")
        if h != hero or len(tag) != 64:
            continue
        p = ROOT / f"{s}.npz"
        if digest(p) != tag:
            raise ValueError("snapshot changed")
        with np.load(p, allow_pickle=False) as data:
            r = {k: v.item() if v.ndim == 0 else v for k, v in data.items()}
        rows.append(({"take": r["cls_kind"] == 17, "returns": r.pop("returns")}, r))
    for p, (_, r) in zip(predict(actor("middle"), rows), rows, strict=True):
        if not np.allclose(
            p, torch.tensor(r["logits"]).softmax(0).numpy(), atol=5e-6, rtol=0
        ):
            raise ValueError("reference mismatch")
    return rows


def signs(r):
    """Identical comparison for every actor. Do not select examples by model output."""
    take = np.asarray(r["take"], bool)
    value = np.asarray(r["returns"])[:, :, :2].mean(2)
    gap = value[:, ~take].squeeze(1) - value[:, take].mean(1)
    if len(gap) != 2 or not np.isfinite(gap).all():
        raise ValueError("need two paired streams")
    return gap


def ordering(gaps, n, p):
    positive = (gaps > 1e-5).all(1)
    negative = (gaps < -1e-5).all(1)
    i, j = np.where(positive[:, None] & negative[None, :] & (n[:, None] == n[None, :]))
    scores = p[i] - p[j]
    acc = (scores > 1e-7).astype(float) + 0.5 * (np.abs(scores) <= 1e-7)
    return {
        "stop": int(positive.sum()),
        "take": int(negative.sum()),
        "pairs": len(i),
        "auc": float(acc.mean()) if len(i) else None,
        "spread": float(scores.mean()) if len(i) else None,
        "mean": float(p.mean()),
        "sd": float(p.std()),
        "stop_mean": float(p[positive].mean()) if positive.any() else None,
        "take_mean": float(p[negative].mean()) if negative.any() else None,
        "agreement": float(np.mean(np.sign(gaps[:, 0]) == np.sign(gaps[:, 1]))),
    }


def inspect(rows):
    gaps = np.vstack([signs(r) for r, _ in rows])
    n = np.array([r["n_classes"] for _, r in rows])
    out = {"n": len(rows), "actors": {}}
    stops = {}
    for k in ACTORS:
        probs = predict(actor(k), rows)
        entries = [
            contrast(p, r["take"], r["returns"])
            for p, (r, _) in zip(probs, rows, strict=True)
        ]
        stops[k] = np.asarray([e["skip"] for e in entries])
        out["actors"][k] = {
            "common": ordering(gaps, n, stops[k]),
            "own": summarize(entries),
        }
    for k in ("off", "boost"):
        if not np.allclose(stops[k], stops["full"], rtol=0, atol=2e-6):
            raise ValueError("skip shifted with KG")
    # Difference in expected one-step value of replacing only the gate.
    shift = stops["full"] - stops["fade"]
    gain = shift * gaps.mean(1)
    rng = np.random.default_rng(894)
    samples = rng.choice(gain, size=(5000, len(gain)), replace=True).mean(1)
    out["common_uniform_cards"] = {
        "delta": float(gain.mean()),
        "ci": np.quantile(samples, [0.025, 0.975]).tolist(),
        "movement": float(abs(shift).mean()),
    }
    return out


def main():
    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "panel": digest(PANEL_FILE),
        "late": digest(ROOT / "index.json"),
        "actors": {k: stamp(k) for k in ACTORS},
        "fresh": {h: inspect(panel(h)) for h in HEROES},
        "act2": {h: inspect(late(h)) for h in HEROES},
    }
    Path("results/graph89-stop.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
