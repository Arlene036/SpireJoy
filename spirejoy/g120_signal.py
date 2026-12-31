"""Check whether the training labels replicate on other streams, before fitting."""

from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g118_train import teacher
from g120_bank import BASE, FIELDS, KINDS, REPS, rows
from g120_train import per_stream, value
from v8_collect import digest

OUT = Path("results/graph120-signal.json")


def labels(y):
    terminal = y[:, :, FIELDS.index("return")]
    return {
        "terminal": terminal.mean(0),
        "previous": ((terminal + y[:, :, FIELDS.index("local")]) / 2).mean(0),
        "plain": per_stream(y).mean(0),
        "shrunken": value(y),
    }


def study(r, scales):
    """Four kinds of target, one unshrunk held outcome. No best-of selection."""
    y = r["results"]
    p = r["prob"].astype(float)
    measures = []
    for t in range(REPS):
        f = np.delete(y, t, axis=0)
        o = per_stream(y)[t]
        out = {}
        for key, v in labels(f).items():
            d = teacher(p, v, scales[t][key]) - p
            out[key + "/fit"] = d @ per_stream(f).mean(0)
            out[key + "/test"] = d @ o
            for k in ("clear", "stage", "return", "J"):
                out[key + "/" + k] = d @ y[t, :, FIELDS.index(k)]
        measures.append(out)
    a = {key: np.mean([d[key] for d in measures]) for key in measures[0]}
    a.update(
        matched=y[:, :, FIELDS.index("matched")].min(),
        clear=p @ y[:, :, FIELDS.index("clear")].mean(0),
        sensitive=float(np.ptp(y[:, :, FIELDS.index("clear")].mean(0)) > 0),
        degenerate=float(np.ptp(value(y)) < 1e-7),
    )
    return a


def report():
    data = list(rows("train"))
    d = {
        "source": digest(Path(__file__)),
        "data": digest(BASE / "train/complete.json"),
        "groups": {},
    }
    for kind in KINDS:
        group = [r for r in data if r["dtype"] == kind]
        # Within a fold, use a single common scale across heroes. Estimate it only
        # from the two fit streams in that fold (no third-stream leakage).
        scales = []
        for i in range(REPS):
            values = [labels(np.delete(r["results"], i, axis=0)) for r in group]
            scales.append(
                {
                    key: float(np.sqrt(np.mean([v[key].var() for v in values])))
                    for key in values[0]
                }
            )
        d[str(kind)] = scales
        for h in HEROES:
            sub = [r for r in group if r["hero"] == h]
            stats = [study(r, scales) for r in sub]
            d["groups"][f"{h}/{kind}"] = {
                "count": len(sub),
                "rooms": {
                    k: sum(r["room120"] == k for r in sub)
                    for k in ("boss", "elite", "monster")
                },
                "estimates": {k: paired([s[k] for s in stats]) for k in stats[0]},
            }
    return d


if __name__ == "__main__":
    d = report()
    for k, v in d["groups"].items():
        print(k, v["rooms"], v["estimates"]["shrunken/test"], flush=True)
    OUT.write_text(encode(d) + "\n")
