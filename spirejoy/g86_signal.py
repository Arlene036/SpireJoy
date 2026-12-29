"""How often does an action advantage on one stream survive another draw?"""

import json
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g86_fights import PANEL, ROOT
from g86_panel import COUNT, START
from g86_panel import ROOT as DRAFT
from v8_collect import digest


def sign_transfer(y):
    """Re-evaluate the first stream's winning pairs on the second, and vice versa."""
    if len(y) != 2 or not np.isfinite(y).all():
        raise ValueError("expected paired streams")
    d = y[:, :, None] - y[:, None, :]
    informative = d > 1e-8
    if not informative.any():
        return None
    row = []
    for a, b in ((0, 1), (1, 0)):
        pairs = informative[a]
        if not pairs.any():
            continue
        transfer = d[b][pairs]
        row.append(
            [
                np.mean(d[a][pairs]),
                np.mean(transfer),
                np.mean(transfer > 1e-8),
                np.mean(transfer < -1e-8),
                np.mean(abs(transfer) <= 1e-8),
            ]
        )
    return np.mean(row, axis=0)


def summarize(dataset):
    out = {}
    for k, rows in dataset.items():
        x = [delta for y in rows if (delta := sign_transfer(y)) is not None]
        out[k] = {
            "menus": len(rows),
            "live": len(x),
            "metrics": {
                key: paired(col)
                for key, col in zip(
                    ("fit", "other", "same", "reverse", "tie"),
                    np.array(x).T,
                    strict=True,
                )
            }
            if x
            else {},
        }
    return out


def main():
    drafts = Path("results/graph86-panel.json")
    meta = json.loads(drafts.read_text())
    panel = json.loads(PANEL.read_text())
    if panel["actor"] != meta["source"]["actor"]:
        raise ValueError("reference mismatch")
    out = {
        "source": digest(Path(__file__)),
        "panel": digest(drafts),
        "fights": digest(PANEL),
        "heroes": {},
    }
    for h in HEROES:
        by = out["heroes"][h] = {}
        for act, group in panel["heroes"][h].items():
            values = []
            for r in group["valid"]:
                p = ROOT / r["file"]
                if digest(p) != r["hash"]:
                    raise ValueError("replay mismatch")
                with np.load(p, allow_pickle=False) as z:
                    values.append(z["returns"])
            by[act] = summarize(
                {
                    "clear": [x[:, :, 0] for x in values],
                    "terminal": [(x[:, :, 1] + x[:, :, -1]) / 2 for x in values],
                }
            )
        values = []
        for s in range(START, START + COUNT):
            r = json.loads((DRAFT / f"{h}-{s}.json").read_text())
            if r["source"] != meta["source"] or s != r["opening"] or h != r["hero"]:
                raise ValueError("wrong snapshot")
            if r["status"] == "ok":
                values.append(np.array(r["returns"]))
        by["draft"] = summarize(
            {
                "clear": [x[:, :, 2] for x in values],
                "terminal": [x[:, :, :2].mean(2) for x in values],
                "win": [x[:, :, 0] for x in values],
            }
        )
    Path("results/graph86-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
