"""Separate graph preference, policy resistance and continuation value on fixed menus."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g73_probe import summarize
from g81_gate import predict
from g85_conflict import coverage
from g88_audit import PANEL_FILE, actor, panel
from g88_eval import file, read
from g88_play import stamp
from v8_collect import digest

RAW = (
    "base_raw",
    "binary_raw",
    "middle_raw",
    "dense_raw",
    "broad_raw",
    "repeat_raw",
    "full_raw",
)
T = 0.35


def measurements(bias, returns, prob):
    """Higher graph bias minus lower on every distinguishable pair of cards."""
    b = np.array(bias)
    y = np.asarray(returns)
    i, j = np.where(b[:, None] > b[None, :] + 1e-6)
    if not len(i):
        return None
    observed = y[:, i] - y[:, j]
    stable = (observed[0] * observed[1] > 0) & (np.abs(observed).min(0) > 1e-8)
    gaps = {}
    out = {
        "pairs": len(i),
        "stable": int(stable.sum()),
        "graph_agree": float(np.mean(observed[0, stable] > 0))
        if stable.any()
        else None,
        "graph_return": float(observed.mean()),
    }
    for k, x in prob.items():
        if not np.all(np.isfinite(x)) or min(x) <= 0:
            raise ValueError("unusable probabilities")
        gaps[k] = T * (np.log(x[i]) - np.log(x[j]))
        out[k + "_opposed"] = float((gaps[k] < -1e-6).mean())
        if k.endswith("_raw"):
            out[k + "_gap"] = float(gaps[k].mean())
    for k, scale in (("full", 1), ("boost", 4)):
        if not np.allclose(
            gaps[k], gaps["full_raw"] + scale * (b[i] - b[j]), atol=1e-5, rtol=0
        ):
            raise ValueError("card log odds disagree with graph")
        a, c = prob[k].argmax(), prob["full_raw"].argmax()
        out[k + "_changed"] = int(a != c)
        out[k + "_switch_gain"] = float((y[:, a] - y[:, c]).mean()) if a != c else None
    for k in RAW[1:]:
        out[k + "_shift"] = float((gaps[k] - gaps["base_raw"]).mean())
    out["full_dense"] = float((gaps["full_raw"] - gaps["dense_raw"]).mean())
    out["full_middle"] = float((gaps["full_raw"] - gaps["middle_raw"]).mean())
    return out


def analyze(data):
    preds = {k: predict(actor(k), data) for k in (*RAW, "full", "boost")}
    rows = []
    for idx, (r, _) in enumerate(data):
        m = np.asarray(r["take"])
        y = np.asarray(r["returns"])[:, m, :2].mean(2)
        item = measurements(
            np.asarray(r["bias"])[m], y, {k: v[idx][m] for k, v in preds.items()}
        )
        if item is not None:
            rows.append(item)
    return {
        "total": len(data),
        "eligible": len(rows),
        "stats": summarize(rows) if rows else {},
    }


def main():
    torch.set_num_threads(1)
    graph = Path("runs/g39/fast/build/examples/solo.json")
    lex = json.loads(graph.read_text())
    result = {
        "lexicon": digest(graph),
        "data": digest(file("middle")),
        "full_data": digest(file("full")),
        "comparison": {h: coverage(rs, lex) for h, rs in read("full").items()},
        "coverage": {h: coverage(rs, lex) for h, rs in read("middle").items()},
        "source": digest(Path(__file__)),
        "panel": digest(PANEL_FILE),
        "actors": {
            k: stamp(k)
            for k in (
                "base",
                "binary",
                "middle",
                "dense",
                "broad",
                "repeat",
                "full",
                "boost",
            )
        },
        "heroes": {h: analyze(panel(h)) for h in HEROES},
    }
    Path("results/graph88-conflict.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
