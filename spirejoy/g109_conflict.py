"""Frozen-trajectory diagnostics, never an input to the two training runs."""

from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g100_bank import FIELDS
from g102_bank import INDEX as HOLD
from g102_bank import read as held
from g109_bank import INDEX, read
from v8_collect import digest


def rules(y):
    if y.ndim != 3 or y.shape[0] != 3 or y.shape[2] != 7 or not (y[:, :, 6] == 1).all():
        raise ValueError("requires complete three-stream data")
    p = y[:, :, 2:5].mean(2)
    q = y[:, :, 5]
    return {
        "terminal": (y[:, :, 0] + y[:, :, 1]) * 0.5,
        "quality": q,
        "survival": p,
        "mix": p * (0.5 + 0.5 * q),
    }


def vote(z):
    v = z[:2].mean(0)
    top = v >= v.max() - 1e-8
    return top / top.sum()


def disagreements(y):
    # One draw per opening, one vote per opening regardless of menu size.
    # On stream 3 count ordered pairs with different progress and lower reward.
    r = rules(y)
    p = r["survival"][2]
    i, j = np.where(p[:, None] > p[None, :])
    if not len(i):
        return None
    out = {"pairs": len(i)}
    for k in ("quality", "terminal", "mix"):
        gap = r[k][2, i] - r[k][2, j]
        out[k + "_worse"] = float((gap < -1e-8).mean())
        out[k + "_tied"] = float((np.abs(gap) <= 1e-8).mean())
        out[k + "_gap"] = float(gap.mean())
    return out


def summary(rows):
    valid = [r["returns"] for r in rows if (r["returns"][:, :, 6] == 1).all()]
    mixed = [d for y in valid if (d := disagreements(y)) is not None]
    contrasts = {}
    for x, other in [("mix", "terminal"), ("mix", "survival"), ("terminal", "quality")]:
        values = []
        for y in valid:
            r = rules(y)
            values.append((vote(r[x]) - vote(r[other])) @ y[2, :, :6])
        contrasts[x + "-" + other] = {
            field: paired(v)
            for field, v in zip(FIELDS[:-1], np.array(values).T, strict=True)
        }
    return {
        "n": len(rows),
        "valid": len(valid),
        "discordant": len(mixed),
        "pairs": sum(r["pairs"] for r in mixed),
        "rates": {k: paired([r[k] for r in mixed]) for k in mixed[0] if k != "pairs"}
        if mixed
        else {},
        "contrasts": contrasts,
    }


def main():
    train, test = read(), held()
    if {r["opening"] for r in train} & {r["opening"] for r in test}:
        raise ValueError("evaluation overlap")
    out = {
        "train": digest(INDEX),
        "held": digest(HOLD),
        "source": digest(Path(__file__)),
    }
    for split, rows in (("train", train), ("held", test)):
        out[split + "_panel"] = {
            h: summary([r for r in rows if r["hero"] == h]) for h in HEROES
        }
        for h, r in out[split + "_panel"].items():
            print(
                split,
                h,
                r["discordant"],
                r["rates"]["terminal_worse"],
                r["contrasts"]["mix-terminal"]["clear3"],
            )
    Path("results/graph109-conflict.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
