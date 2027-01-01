"""Paired continuation diagnostics, holding post-pick play fixed at the parent policy."""

import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

import g126_collect as source
from g26_eval import HEROES, encode
from g65_panel import paired
from g126_reliability import gains
from g127_bank import MARK
from g127_return import per_stream, records
from v8_collect import digest
from v9_data import decode

EDGES = source.parent.folder(source.parent.ARMS["joint"]) / "edges.json"


def soft(x):
    p = np.exp(x - x.max())
    return p / p.sum()


def replay(z, g, card):
    """Scale the graph in the conditional card distribution. Leave skip untouched."""
    p = soft(z)
    out = {}
    for scale in (0, 1, 4):
        q = p.copy()
        if card.any():
            q[card] = p[card].sum() * soft(z[card] + (scale - 1) * g[card] / 0.35)
        if not np.isclose(q.sum(), 1) or not np.array_equal(q[~card], p[~card]):
            raise ValueError("invalid projection")
        out[scale] = q
    return out


def analyze(r, edge, weight, q):
    y = np.asarray(q["ys"], dtype=float)
    scores = per_stream(y)
    card = r["cls_kind"] == 17
    graph = np.asarray(edge) @ weight
    probs = replay(r["logits"].astype(float), graph, card)
    if len(graph) != q["n"]:
        raise ValueError("wrong menu")
    cells = {}
    counts = Counter(
        menus=1,
        options=q["n"],
        wins=int(y[:, :, 6].sum()),
        advances=int(y[:, :, 7].sum()),
        active=int(card.sum() > 1 and np.ptp(graph[card]) > 1e-9),
    )
    p = probs[1]
    counts["peaked"] = int(p.max() >= 0.995)
    counts["rare_options"] = int((p < 0.01).sum())
    warm = p.copy()
    if card.any():
        warm[card] = p[card].sum() * soft(r["logits"][card].astype(float) * 0.5)
    cells["warm/tv"] = float(abs(warm - p).sum() / 2)
    diff = np.zeros_like(graph)
    if card.any():
        diff[card] = (
            p[card]
            * (graph[card] - soft(r["logits"][card].astype(float)) @ graph[card])
            / 0.35
        )
    for a, b in ((1, 0), (4, 1)):
        tag = f"{a}-{b}/"
        counts[tag + "flip"] = int(probs[a].argmax() != probs[b].argmax())
        cells[tag + "tv"] = float(abs(probs[a] - probs[b]).sum() / 2)
    for name, v in (
        ("progress", scores[:, :, 0]),
        ("joint", scores[:, :, 1]),
        ("first", y[:, :, 0]),
        ("three", y[:, :, 1]),
        ("far", y[:, :, 2]),
        ("win", y[:, :, 6]),
    ):
        selected, held = gains(v)
        means = v.mean(0)
        counts[name + "/vary"] = int(np.ptp(means) > 1e-9)
        cells[name + "/warm"] = float((warm - p) @ means)
        cells[name + "/vs_uniform"] = float(p @ means - means.mean())
        cells[name + "/selected"] = selected
        cells[name + "/held"] = held
        cells[name + "/derivative"] = float(diff @ means)
        for a, b in ((1, 0), (4, 1)):
            cells[name + f"/{a}-{b}"] = float((probs[a] - probs[b]) @ means)
    # Compare a pick chosen using two other streams against the actual parent.
    # Leave the policy unchanged unless all maximizers together have <1% mass.
    held = []
    v = scores[:, :, 1]
    for i in range(len(v)):
        z = np.delete(v, i, axis=0).mean(0)
        best = np.isclose(z, z.max(), atol=1e-10, rtol=0)
        if p[best].sum() >= 0.01:
            held.append(0.0)
            continue
        counts["rare_folds"] += 1
        gap = float(v[i, best].mean() - v[i] @ p)
        counts["rare_positive"] += int(gap > 1e-9)
        counts["rare_negative"] += int(gap < -1e-9)
        held.append(gap)
    cells["rare_joint_lift"] = float(np.mean(held))
    return counts, cells


def aggregate(items):
    grouped = defaultdict(list)
    counts = Counter()
    wins = Counter()
    for s, c, values in items:
        if c["wins"]:
            wins[s] += c["wins"]
        grouped[s].append(values)
        counts.update(c)
    if not items:
        return {"openings": 0}
    means = {
        k: paired([np.mean([r[k] for r in group]) for group in grouped.values()])
        for k in items[0][2]
    }
    return {
        "openings": len(grouped),
        "totals": counts,
        "by_opening": means,
        "winning_openings": len(wins),
        "most_wins_one_opening": max(wins.values(), default=0),
    }


def report():
    weight = np.array(json.loads(EDGES.read_text())["coefficients"])
    rows = defaultdict(list)
    for key, part in groupby(records(), key=lambda x: x[0]):
        p = source.ROOT / (key + ".bin")
        x = source.load(p)
        h = x["origin"]["hero"]
        s = x["origin"]["opening"]
        edges = dict(x["draft"])
        data = {r["index"]: r for r in decode(p) if r["dtype"] == 10}
        for _, q in part:
            if q.get("cap"):
                continue
            j = q["j"]
            c, v = analyze(data[j], edges[j], weight, q)
            for tag in ("all", str(q["act"])):
                rows[h, tag].append((s, c, v))
    return {
        "source": {
            str(p): digest(Path(p))
            for p in (
                MARK,
                source.MARK,
                EDGES,
                "g127_signal.py",
                "g127_return.py",
                "g126_reliability.py",
                "g65_panel.py",
            )
        },
        "heroes": {
            h: {tag: aggregate(rows[h, tag]) for tag in ("all", "2", "3")}
            for h in HEROES
        },
    }


if __name__ == "__main__":
    Path("results/graph127-signal.json").write_text(encode(report()) + "\n")
