"""Post hoc replication on one flagged Silent hand. This module is offline evaluation only."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from audit124_hand import ACTOR, REPS, ROOT, bank, settings, stamp
from g26_eval import encode
from g53_screen import execute
from g55_bank import offset
from v8_collect import digest

OPENING, J, EXTRA = 301700159, 81, 32
FIRST = ROOT / f"{OPENING}-{J}.npz"
TRIAL = ROOT.parent / "repeat-hand.npz"
OUT = Path("results/graph124-repeat.json")


def soft(z):
    v = np.exp(z.astype(float) - float(z.max()))
    return v / v.sum()


def report():
    with np.load(FIRST) as x, np.load(TRIAL) as y:
        if not np.array_equal(x["results"], y["results"][:REPS]) or any(
            not np.array_equal(x[k], y[k]) for k in x.files if k != "results"
        ):
            raise ValueError("original streams changed")
        a = y["results"][REPS:]
        z = y["logits"]
        if a.shape != (EXTRA, len(z), len(bank.FIELDS)) or not np.all(
            a[:, :, bank.FIELDS.index("matched")] == 1
        ):
            raise ValueError("changed menu or encounter")
        bare = soft(z - y["edge"][:, 0] / 0.30)
        data = []
        for i, (t, k) in enumerate(zip(y["cls_tok"], y["cls_kind"], strict=True)):
            d = {
                "kind": int(k),
                "entity": int(y["cat"][t, 17]),
                "bare_probability": float(bare[i]),
                "search_probability": float(soft(z)[i]),
            }
            for m in ("clear", "three", "stage", "won"):
                r = bank.FIELDS.index(m)
                d[m] = [int(x["results"][:, i, r].sum()), int(a[:, i, r].sum())]
            data.append(d)
        return {
            "code": digest(Path(__file__)),
            "actor": stamp(ACTOR),
            "opening": OPENING,
            "step": J,
            "floor": int(y["floor120"]),
            "first": REPS,
            "extra": EXTRA,
            "taken": int(y["a"]),
            "menu": data,
        }


if __name__ == "__main__":
    c, e = settings(ACTOR, "Silent", OPENING, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    with patch.object(bank, "REPS", REPS + EXTRA):
        if bank.sweep(c, e, g, 1, J, offset(g, J, True), TRIAL) == "cap":
            raise ValueError("incomplete extensions")
    OUT.write_text(encode(report()) + "\n")
