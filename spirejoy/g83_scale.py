"""Does the graph hide a learned difference between two reward treatments?

Change the external bias in both policies at once. Reuse one menu and four
independent downstream evaluations per held-out opening. No model updates.
"""

import json
from pathlib import Path

import numpy as np
import torch

from g26_model import batch
from g27_graph import COEFS
from g70_panel import distribution
from g83_gate import actor
from g83_late import HEROES, PANEL, digest, encode, inputs, paired, stamp

ARMS = ("full", "strict", "prior", "base")
SCALES = (0, 0.25, 0.5, 1, 2, 4)


def raw(model, rows):
    scores = []
    for i in range(0, len(rows), 32):
        b, e, _, mask = batch(rows[i : i + 32])
        z = model(b, e) - e @ model.edges
        scores.extend(x[t].double().numpy() for x, t in zip(z, mask, strict=True))
    return scores


def compare(x, y, g, take, returns):
    if (
        not np.any(take)
        or take.ndim != 1
        or take.shape != x.shape
        or y.shape != x.shape
        or returns.shape != x.shape
        or g.shape != x.shape
    ):
        raise ValueError("unmatched candidates")
    out = {}
    for s in SCALES:
        p, q = (distribution(z, s * g, take, 0.35) for z in (x, y))
        out[str(s)] = {
            "flip": int(p.argmax() != q.argmax()),
            "tv": float(0.5 * np.sum(np.abs(p - q))),
            "target": float((p - q) @ returns),
            "card_flip": int(p[take].argmax() != q[take].argmax()),
        }
    out["size"] = {
        "net": float(np.ptp((x - y)[take])),
        "graph": float(np.ptp(g[take])),
        "edge": int(np.ptp(g[take]) > 1e-6),
        "hidden": int(out["0"]["flip"] and not out["1"]["flip"]),
        "exposed": int(not out["0"]["flip"] and out["1"]["flip"]),
    }
    return out


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    late = Path("results/graph83-late.json")
    report = json.loads(late.read_text())
    if report["manifest"] != digest(PANEL / "manifest") or any(
        report["actors"][k] != stamp(k) for k in ARMS
    ):
        raise ValueError("different generation")
    info = json.loads((PANEL / "manifest").read_text())["records"]
    doc = {"code": digest(Path(__file__)), "source": digest(late), "heroes": {}}
    for h in HEROES:
        rows = []
        for hero, s, *_ in inputs():
            if h != hero:
                continue
            f = PANEL / f"{h}-{s}.npz"
            if info[f.name] != digest(f):
                raise ValueError("changed menu")
            with np.load(f, allow_pickle=False) as z:
                rows.append({k: v.item() if v.ndim == 0 else v for k, v in z.items()})
        scores = {k: raw(actor(k), rows) for k in ARMS}
        out = doc["heroes"][h] = {}
        for a, b in (("full", "strict"), ("strict", "prior"), ("strict", "base")):
            comparisons = [
                compare(
                    x,
                    y,
                    np.asarray(r["edge"]) @ COEFS["strong"],
                    r["cls_kind"] == 17,
                    r["outcomes"][:, :, 0].mean(0),
                )
                for r, x, y in zip(rows, scores[a], scores[b], strict=True)
            ]
            key = a + "-" + b
            check = report["heroes"][h]["changes"][key]
            if sum(c["1"]["flip"] for c in comparisons) != check[
                "argmax"
            ] or not np.isclose(
                np.mean([c["1"]["tv"] for c in comparisons]),
                check["tv"][0],
                rtol=0,
                atol=1e-6,
            ):
                raise ValueError("published projection does not replay")
            out[key] = {
                s: {
                    m: paired([q[s][m] for q in comparisons])
                    if m in ("tv", "target", "net", "graph")
                    else sum(q[s][m] for q in comparisons)
                    for m in v
                }
                for s, v in comparisons[0].items()
            }
    Path("results/graph83-scale.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    run()
