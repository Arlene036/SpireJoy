"""How often does an action advantage on one stream survive another draw?"""

import json
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g85_boss import summary
from g86_elite import stats
from g86_signal import summarize
from g87_fights import PANEL, ROOT
from g87_panel import COUNT, START
from g87_panel import ROOT as DRAFT
from v8_collect import digest


def crossgrade(y):
    """Select on one stream, grade on the other. Average all ties exactly."""
    if y.ndim != 3 or y.shape[0] != 2 or y.shape[2] != 6 or not np.isfinite(y).all():
        raise ValueError("two complete streams expected")
    clear, j, local, through, _, w = y.transpose(2, 0, 1)
    r = 0.5 * (j + w)
    result = {}
    for key, v in (
        ("clear", clear),
        ("this_fight", local),
        ("through", through),
        ("terminal", r),
    ):
        best = v >= v.max(axis=1, keepdims=True) - 1e-9
        change = best / best.sum(axis=1, keepdims=True) - 1 / best.shape[1]
        for what, test in (("clear", clear), ("terminal", r)):
            result[key + "_to_" + what] = float((change * test[::-1]).sum() / 2)
    return result


def attribution(ys):
    rows = [crossgrade(y) for y in ys]
    return {
        "n": len(ys),
        "held": {k: paired([row[k] for row in rows]) for k in rows[0]} if rows else {},
        "split": summary([{"status": "ok", "values": y} for y in ys]),
    }


def main():
    drafts = Path("results/graph87-panel.json")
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
    all_fights = []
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
            all_fights.extend(values)
            by[act]["attribution"] = attribution(values)
            by[act]["breakdown"] = stats([x[:, :, 0] for x in values])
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
    out["diagnostic"] = attribution(all_fights)
    Path("results/graph87-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
