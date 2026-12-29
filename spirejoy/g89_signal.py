"""How often does an action advantage on one stream survive another draw?"""

import json
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g86_elite import stats
from g86_signal import summarize
from g87_signal import attribution
from g88_fights import PANEL, ROOT
from g89_panel import COUNT, START
from g89_panel import ROOT as DRAFT
from v8_collect import digest


def main():
    drafts = Path("results/graph89-panel.json")
    meta = json.loads(drafts.read_text())
    panel = json.loads(PANEL.read_text())
    from g88_play import stamp as prior
    from g89_play import stamp

    if panel["actor"] != prior("middle") or meta["source"]["actor"] != stamp("dense"):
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
    Path("results/graph89-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
