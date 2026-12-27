"""Apply all policies to the exact same untouched menus using two fresh return streams.

Only the first action is reweighted. Each subsequent choice uses Full.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from g26_eval import HEROES, encode
from g26_model import batch
from g57_context import soft
from g65_panel import paired
from g68_audit import load
from g69_policy import policy
from g72_pressure import diagnose
from g73_panel import COUNT, ROOT, START
from g73_play import ARMS, folder, stamp
from v8_collect import digest


def diff(p, ref, y):
    if y.ndim != 2 or y.shape != (2, len(p)) or ref.shape != p.shape:
        raise ValueError("incomplete paired values")
    if not all(np.all(x >= 0) and np.isclose(x.sum(), 1) for x in (p, ref)):
        raise ValueError("invalid distribution")
    delta = p - ref
    gap = y - y[:, [ref.argmax()]]
    rare = ref < 0.01
    better = rare & np.all(gap > 1e-8, axis=0)
    worse = rare & np.all(gap < -1e-8, axis=0)
    return {
        "better": float(delta[better].sum()) if better.any() else None,
        "worse": float(delta[worse].sum()) if worse.any() else None,
        "better_total": float(delta[better].sum()),
        "worse_total": float(delta[worse].sum()),
        "change": float(np.argmax(p) != np.argmax(ref)),
        "tv": float(np.abs(delta).sum() / 2),
    }


def summarize(items):
    out = {}
    for k in items[0]:
        v = [x[k] for x in items if x[k] is not None]
        out[k] = {"n": len(v), "interval": paired(v) if v else None}
    return out


@torch.no_grad()
def infer(cfg, items):
    net = load(folder(cfg))
    net.edges.mul_(cfg.graph)
    prob = []
    for i in range(0, len(items), 32):
        b, e, _, mask = batch(items[i : i + 32])
        logits, _ = policy(net, b, e, "split")
        x = F.softmax(logits.masked_fill(~mask, -1e7), 1)
        prob.extend(a[m].numpy().astype(float) for a, m in zip(x, mask, strict=True))
    return prob


def inspect(h, panel):
    rows = []
    snaps = []
    for s in range(START, START + COUNT):
        p = ROOT / f"{h}-{s}.json"
        r = json.loads(p.read_text())
        if r["source"] != panel["source"] or (r["hero"], r["opening"]) != (h, s):
            raise ValueError("wrong panel actor or state")
        if r["status"] != "ok":
            continue
        f = p.with_suffix(".npz")
        if digest(f) != r["snapshot"]:
            raise ValueError("different observation")
        with np.load(f, allow_pickle=False) as z:
            snap = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
        if not np.allclose(snap["logits"], r["scores"], atol=5e-5, rtol=0):
            raise ValueError("logged scores differ")
        snaps.append(snap)
        rows.append(r)
    if not rows or len(rows) != panel["heroes"][h]["n"]:
        raise ValueError("missing states")
    scores = {k: infer(a, snaps) for k, a in ARMS.items() if k != "block"}
    pressure = [diagnose(r) for r in rows]
    check = {"n": len(rows)}
    for key in pressure[0]:
        if key.startswith(("low_", "both_", "better")):
            check[key] = sum(r[key] for r in pressure)
        else:
            check.update(summarize([{key: v[key]} for v in pressure]))
    result = {}
    maxerr = 0.0
    for k, ref in [("full", a) for a in scores if a != "full"] + [
        ("all", "mean"),
        ("future", "mean"),
        ("mean", "prior"),
    ]:
        values = []
        for j, r in enumerate(rows):
            err = float(np.max(np.abs(scores["full"][j] - soft(np.array(r["scores"])))))
            maxerr = max(maxerr, err)
            if err > 5e-6:
                raise ValueError(("mismatched sampling", err))
            p, q = scores[k][j], scores[ref][j]
            z = np.array(r["returns"])
            entry = diff(p, q, z[:, :, :2].mean(2))
            entry.update(
                {
                    key: float((p - q) @ z[:, :, i].mean(0))
                    for i, key in ((0, "win"), (1, "joy"), (4, "clear3"), (5, "boss"))
                }
            )
            values.append(entry)
        result[k + "-" + ref] = summarize(values)
    return {"pressure": check, "maxerr": maxerr, "effects": result}


def main():
    torch.set_num_threads(1)
    source = Path("results/graph73-panel.json")
    panel = json.loads(source.read_text())
    if panel["source"]["actor"] != stamp("full"):
        raise ValueError("wrong panel")
    stats = {h: inspect(h, panel) for h in HEROES}
    out = {
        "code": digest(Path(__file__)),
        "panel": digest(source),
        "models": {k: stamp(k)["source"] for k in ARMS},
        "heroes": stats,
    }
    Path("results/graph73-probe.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
