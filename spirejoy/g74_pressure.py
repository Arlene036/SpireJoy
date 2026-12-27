"""Isolate changes in the take readout from changes in the shared representations."""

import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g74_gate import panel, predict
from g74_play import BASE, KEYS, PRE
from g74_train import SAVES, read_net
from v8_collect import digest


def decomposition(a, b, c, d):
    # a=neither, b=take only, c=representation only, d=both
    delta = d - a
    head = ((b - a) + (d - c)) / 2
    trunk = ((c - a) + (d - b)) / 2
    if not np.allclose(head + trunk, delta, atol=1e-10):
        raise ValueError("nonadditive estimate")
    return {
        "initial": paired(a),
        "head_only": paired(b),
        "body_only": paired(c),
        "trained": paired(d),
        "head": paired(head),
        "body": paired(trunk),
        "interaction": paired(d - c - b + a),
    }


def swap(data, i):
    a = read_net(BASE / "full" / "step0")
    b = read_net(BASE / "full" / f"step{i}")

    def skip(body, head):
        n = deepcopy(body)
        n.take.load_state_dict(head.take.state_dict())
        return np.array(
            [
                p[~np.array(r["take"])].item()
                for p, (r, _) in zip(predict(n, data), data, strict=True)
            ]
        )

    return decomposition(skip(a, a), skip(a, b), skip(b, a), skip(b, b))


def gap(m, has_win):
    n = m["options"]
    y = np.array(m["values"], dtype=float).reshape(-1, n, 6)
    z = np.array(m["scores"])
    kind = np.array(m["kinds"])
    if (
        n != len(kind)
        or z.shape != kind.shape
        or not np.isfinite(z).all()
        or len(y) not in (1, 2)
    ):
        raise ValueError("mismatched legal menu")
    card = kind == 17
    if card.sum() != n - 1 or (kind == 18).sum() != 1:
        return None
    p = np.exp(z - z.max())
    p /= p.sum()
    q = y.mean(0)
    take = p[card] / p[card].sum()
    delta = q[~card][0] - take @ q[card]
    skip = p[~card].item()
    advantage = (
        delta[0]
        if has_win == "win"
        else 0.5 * (delta[1] + (delta[0] if has_win == "joint" else 0))
    )
    return {
        "skip": skip,
        "joy": delta[1],
        "win": delta[0],
        "local": delta[5],
        "advantage": advantage,
        "grad": advantage * skip * (1 - skip),
        "beats_best": float(q[~card, 1][0] > q[card, 1].max() + 1e-8),
    }


def pressure(records):
    counts = Counter()
    stats = []
    for b in records:
        for m in b["outcomes"]:
            counts["menus"] += 1
            row = gap(
                m,
                "win" if b["reward"] == "W" else "joint" if b["step"] > PRE else "pre",
            )
            if row is None:
                continue
            counts["valid"] += 1
            counts["good"] += int(row["joy"] > 1e-8)
            counts["poor"] += int(row["joy"] < -1e-8)
            counts["best"] += int(row["beats_best"])
            stats.append(row)
    return {
        "counts": counts,
        "avg": {k: float(np.mean([r[k] for r in stats])) for k in stats[0]},
    }


def main(live):
    torch.set_num_threads(1)
    out = {"source": digest(Path(__file__)), "training": {}, "swap": {}}
    for h in HEROES:
        data = panel(h, live)
        out["swap"][h] = {}
        for i in SAVES[1:]:
            if live and not (BASE / f"full/step{i}/scratch.pt").exists():
                continue
            s = swap(data, i)
            out["swap"][h][str(i)] = s
            if live:
                print(
                    h,
                    i,
                    *[
                        round(100 * s[k][0], 3)
                        for k in ("head_only", "body_only", "trained", "head", "body")
                    ],
                )
    for k in KEYS:
        f = BASE / k / "train.jsonl"
        if not f.exists() and live:
            continue
        records = list(map(json.loads, f.read_text().splitlines()))
        chunks = {}
        for i in range(0, len(records) - 15, 16):
            z = pressure(records[i : i + 16])
            chunks[str(i + 16)] = z
            if live and k == "full":
                print(
                    i + 16,
                    z["counts"],
                    [round(z["avg"][j], 6) for j in ("joy", "grad", "skip")],
                )
        out["training"][k] = {"history": digest(f), "chunks": chunks}
    if not live:
        out["panel"] = digest(Path("results/graph74-panel.json"))
        Path("results/graph74-pressure.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] == ["live"])
