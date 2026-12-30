"""Is conditional card ranking tied to the menu's actual context with graph disabled?"""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g81_gate import predict
from g83_train import read_net
from g89_audit import PANEL_FILE, panel
from g95_play import ARMS, KEYS, home, stamp
from v8_collect import digest

METRICS = (
    "flip",
    "TV",
    "skip_absolute",
    "gap_actual",
    "gap_transplant",
    "gap_change",
    "order_change",
)


def transplant(menu, context):
    """Copy complete option tokens. Keep the donor's non-option tokens intact."""
    a, b = menu["cls_tok"], context["cls_tok"]
    for r, i in ((menu, a), (context, b)):
        if (
            list(r["cls_kind"]) != [17, 17, 17, 18]
            or list(r["sec"][i]) != [32, 32, 32, 38]
            or r["dtype"] != 10
            or np.isin(r["pool_tok"], i).any()
            or len(set(i)) != 4
        ):
            raise ValueError("nonstandard menu")
    out = dict(context, edge=np.zeros_like(context["edge"]))
    for k in ("sec", "cat", "cont", "tok_flags"):
        out[k] = context[k].copy()
        out[k][b] = menu[k][a]
    return out


def deck(row):
    # Visible multiplicities of permanent IDs, independent of their listing order.
    mask = row["sec"][row["pool_tok"]] == 27
    return sorted(
        zip(row["pool_vid"][mask].tolist(), row["pool_w"][mask].tolist(), strict=True)
    )


def pairs(rows):
    pool = [
        (m, r)
        for m, r in rows
        if np.ptp(np.asarray(m["bias"])[np.asarray(m["take"], bool)]) > 1e-6
    ]
    pool.sort(key=lambda x: (x[0]["act"], x[0]["floor"], x[0]["opening"]))
    while pool:
        a, x = pool.pop(0)
        for i, (b, y) in enumerate(pool):
            if (
                a["act"] == b["act"]
                and b["floor"] - a["floor"] <= 1
                and deck(x) != deck(y)
            ):
                if a["hero"] != b["hero"] or a["opening"] == b["opening"]:
                    raise ValueError("bad match")
                pool.pop(i)
                yield ((a, x), (b, y))
                break


def compare(meta, actual, other):
    t = np.asarray(meta["take"], bool)
    x, y = actual[t] / actual[t].sum(), other[t] / other[t].sum()
    g = np.asarray(meta["bias"])[t]
    a, b = np.where(g[:, None] > g[None, :] + 1e-6)
    if not len(a):
        raise ValueError("no graph rank contrasts")
    u, v = x[a] - x[b], y[a] - y[b]
    return [
        float(x.argmax() != y.argmax()),
        abs(x - y).sum() / 2,
        abs(actual[~t].sum() - other[~t].sum()),
        u.mean(),
        v.mean(),
        (u - v).mean(),
        (np.sign(u) - np.sign(v)).mean() / 2,
    ]


def matched(h):
    groups = list(pairs(panel(h)))
    data = []
    for (a, x), (b, y) in groups:
        for m, u, v in [(a, x, y), (b, y, x)]:
            data.extend(
                [(m, dict(u, edge=np.zeros_like(u["edge"]))), (m, transplant(u, v))]
            )
    out = {
        "pairs": len(groups),
        "same_floor": sum(a["floor"] == b["floor"] for (a, _), (b, _) in groups),
        "actors": {},
    }

    def aggregate(d):
        return {key: paired(x) for key, x in zip(METRICS, d.T, strict=True)}

    for k in KEYS:
        cells = {}
        for step in (64, 96, 128):
            n = read_net(home(k) / f"step{step}")
            n.mode = ARMS[k].mode
            n.edges.zero_()
            probs = predict(n, data)
            d = (
                np.array(
                    [
                        compare(data[j][0], probs[j], probs[j + 1])
                        for j in range(0, len(data), 2)
                    ]
                )
                .reshape(len(groups), 2, -1)
                .mean(1)
            )
            if not np.isfinite(d).all():
                raise ValueError("invalid probability")
            cells[str(step)] = aggregate(d)
            if step == 64:
                start = d
        cells["delta"] = aggregate(d - start)
        out["actors"][k] = cells
    return out


def main():
    torch.set_num_threads(1)
    with torch.no_grad():
        out = {
            "source": digest(Path(__file__)),
            "panel": digest(PANEL_FILE),
            "actors": {k: stamp(k) for k in KEYS},
            "heroes": {h: matched(h) for h in HEROES},
        }
    Path("results/graph95-context.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
