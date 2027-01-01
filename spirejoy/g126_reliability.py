"""Do relative gains survive another action and search stream on the same menu?"""

from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g126_bank import BASE, FIELDS, rows
from v8_collect import digest

OUT = Path("results/graph126-reliability.json")


def gains(y):
    """Pick all tied maxima uniformly. Compare with the mean of every legal option."""
    if y.ndim != 2 or len(y) != 3 or y.shape[1] < 2 or not np.isfinite(y).all():
        raise ValueError("three complete streams required")
    selected = []
    for i in range(len(y)):
        other = np.delete(y, i, axis=0).mean(0)
        mask = np.isclose(other, other.max(), atol=1e-10, rtol=0)
        selected.append(
            (other[mask].mean() - other.mean(), y[i, mask].mean() - y[i].mean())
        )
    return np.mean(selected, axis=0)


def report():
    menus = list(rows())
    out = {
        "code": {
            str(p): digest(p)
            for p in (Path("g126_reliability.py"), BASE / "train/complete.json")
        }
    }
    for h in HEROES:
        out[h] = {}
        for k in ("survival", "local", "now", "J", "won"):
            results = []
            for r in menus:
                if r["hero"] != h:
                    continue
                z = r["results"]
                if k == "survival":
                    y = sum(
                        w * z[:, :, FIELDS.index(key)]
                        for w, key in ((0.5, "three"), (0.25, "stage"), (0.25, "clear"))
                    )
                else:
                    y = z[:, :, FIELDS.index(k)]
                results.append((*gains(y), int(np.ptp(y.mean(0)) > 1e-9)))
            a, b, c = zip(*results, strict=True)
            out[h][k] = {
                "menus": len(c),
                "different": sum(c),
                "selection": paired(a),
                "replication": paired(b),
            }
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
