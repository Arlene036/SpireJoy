"""Test rank transfer across distinct continuations of held-out menus.

Two-way cross fitting avoids scoring a noisy winner on the draw that selected it.
Each opening, including any tie, contributes exactly once. No policy updates.
"""

import json
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g55_bank import FIELDS
from g65_panel import paired
from g70_panel import COUNT, ROOT, START
from g70_play import stamp
from v8_collect import digest


def compare(values):
    v = np.asarray(values, dtype=float)
    if (
        v.ndim != 3
        or v.shape[0] != 2
        or v.shape[2] != len(FIELDS)
        or v.shape[1] < 2
        or not np.isfinite(v).all()
    ):
        raise ValueError("expected two paired streams")
    v = np.concatenate((v, v[:, :, -3:].mean(2, keepdims=True)), axis=2)
    keys = (*FIELDS, "engine")
    scores = {}
    for criterion in ("joy", "clear3", "boss", "engine"):
        y = v[:, :, keys.index(criterion)]
        top = np.isclose(y, y.max(1, keepdims=True), atol=1e-12, rtol=0)
        delta = top / top.sum(1, keepdims=True) - 1 / top.shape[1]
        own = (delta * y).sum(1)
        scores[criterion] = {
            "contrast": float((~top.all(1)).mean()),
            "fit": float(own.mean()),
            **dict(
                zip(
                    keys,
                    (delta[:, :, None] * v[::-1]).sum(1).mean(0).tolist(),
                    strict=True,
                )
            ),
        }
    return scores


def main():
    source = stamp("full")
    out = {
        "code": digest(Path(__file__)),
        "panel": digest(Path("results/graph70-panel.json")),
        "by_hero": {},
    }
    for h in HEROES:
        rows = []
        for s in range(START, START + COUNT):
            row = json.loads((ROOT / f"{h}-{s}.json").read_text())
            if (row["hero"], row["opening"], row["source"]["actor"]) != (h, s, source):
                raise ValueError("inconsistent menu")
            if row["status"] == "ok":
                rows.append(compare(row["returns"]))
        out["by_hero"][h] = {
            "n": len(rows),
            "gain": {
                k: {q: paired([r[k][q] for r in rows]) for q in a}
                for k, a in rows[0].items()
            },
        }
    Path("results/graph70-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
