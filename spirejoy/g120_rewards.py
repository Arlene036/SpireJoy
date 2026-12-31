"""Post-hoc attribution. Which terminal signals actually distinguish actions?"""

from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g120_bank import BASE, FIELDS, KINDS, REPS, rows
from g120_train import per_stream, value
from v8_collect import digest


def diagnose(r):
    y = r["results"]
    p = r["prob"].astype(float)
    w, j, c, stage, ret = (
        y[:, :, FIELDS.index(k)] for k in ("won", "J", "clear", "stage", "return")
    )
    scores = {
        "W": w,
        "J": j,
        "mixture": (w + j) / 2,
        "settled": ret,
        "weighted": per_stream(y),
    }
    out = {k + "/varies": int(np.ptp(s.mean(0)) > 1e-8) for k, s in scores.items()}
    out["ever_stage"] = int(stage.max())
    out["ever_win"] = int(w.max())
    out["all_lost_here"] = int(not c.any())
    out["all_clear_here"] = int(c.min())
    out["same_best"] = int(
        np.array_equal(j.mean(0).argsort(), scores["mixture"].mean(0).argsort())
    )
    # Pick among tied leaders uniformly, except that a wholly uninformative
    # menu should reproduce the original actor. Use only the other streams.
    for i in range(REPS):
        for key, s in scores.items():
            a = np.delete(s, i, axis=0).mean(0)
            if key == "weighted":
                a = value(np.delete(y, i, axis=0))
            mask = np.max(a) - a < 1e-8
            d = np.zeros_like(p) if mask.all() else mask / mask.sum() - p
            for name, x in (("clear", c), ("stage", stage), ("J", j), ("won", w)):
                k = key + "/" + name
                out[k] = out.get(k, 0.0) + d @ x[i] / REPS
    return out


def report():
    out = {"source": digest(Path(__file__))}
    for part in ("train", "hold"):
        data = list(rows(part))
        groups = {}
        for h in HEROES:
            for kind in KINDS:
                sub = [r for r in data if r["hero"] == h and r["dtype"] == kind]
                d = [diagnose(r) for r in sub]
                groups[f"{h}/{kind}"] = {
                    "menus": len(sub),
                    "stage_clears": int(
                        sum(
                            r["results"][:, :, FIELDS.index("stage")].sum() for r in sub
                        )
                    ),
                    "estimates": {k: paired([v[k] for v in d]) for k in d[0]},
                }
        out[part] = {"source": digest(BASE / part / "complete.json"), "groups": groups}
    return out


if __name__ == "__main__":
    Path("results/graph120-rewards.json").write_text(encode(report()) + "\n")
