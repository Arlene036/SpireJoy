"""One train-independent eligible menu per new seed, then every legal option.

Vary the graph only at the fork. Continue all options with the final full policy.
Drop the stream used to select the menu. Never select a card by ID.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g27_graph import COEFS
from g53_screen import execute
from g55_bank import FIELDS, offset, pay
from g57_context import soft
from g65_panel import paired
from g70_play import BASE, settings, stamp
from v8_collect import digest

START = 180700000
COUNT = 128
REPS = 2
ROOT = BASE / "panel"


def distribution(raw, bias, card, t):
    z = soft(raw)
    z[card] = z[card].sum() * soft((raw + bias)[card] / t)
    return z


def analyze(r):
    take = np.array(r["take"], dtype=bool)
    raw = np.asarray(r["raw"])
    bias = np.asarray(r["bias"])
    off = distribution(raw, 0, take, 0.35)
    actual = distribution(raw, bias, take, 0.35)
    if not np.allclose(actual, soft(np.array(r["scores"])), atol=5e-6, rtol=0):
        raise ValueError("incorrect conditional policy")
    shuffle = []
    for perm in permutations(bias[take]):
        v = bias.copy()
        v[take] = perm
        shuffle.append(distribution(raw, v, take, 0.35))
    alt = {
        "off": off,
        "shuffle": np.mean(shuffle, axis=0),
        "warm": distribution(raw, bias, take, 1.0),
        "boost": distribution(raw, 4 * bias, take, 0.35),
    }
    best = (bias == bias[take].max()) & take
    values = np.mean(r["returns"], axis=0)
    out = {}
    for k, q in alt.items():
        if not np.allclose(q[~take], actual[~take], atol=1e-8):
            raise ValueError("gate changed")
        d = actual - q
        gains = d @ values
        out[k] = {
            "top_mass": float(d[best].sum()),
            "flip": int(actual[take].argmax() != q[take].argmax()),
            "tv": float(np.abs(d).sum() / 2),
            "mixed": float(np.mean(gains[:2])),
            **dict(zip(FIELDS, gains.tolist(), strict=True)),
        }
    return out


def collect(job):
    h, s, source = job
    out = ROOT / f"{h}-{s}.json"
    if out.exists():
        row = json.loads(out.read_text())
        if row["source"] != source or row["hero"] != h or row["opening"] != s:
            raise ValueError("stale menu")
        return row
    c, e = settings("full", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if g["retry"] or g["practice"] or g["restart62"]:
        raise ValueError("bad root")
    row = {"hero": h, "opening": s, "source": source, "status": "missing"}
    menus = []
    context = {x[0]: x for x in g["kg"]}
    for menu in g["picks"]:
        act, floor, cards, idx, j = menu
        if (
            len(cards) < 3
            or len(cards) > 6
            or sum(k == 18 for k, _ in cards) != 1
            or not all(k in (17, 18) for k, _ in cards)
        ):
            continue
        bias = np.asarray(context[j][4]) @ COEFS["strong"]
        if np.ptp([b for b, (k, _) in zip(bias, cards, strict=True) if k == 17]) > 1e-6:
            menus.append(menu)
    if menus:
        act, floor, cards, idx, j = menus[(s - START) % len(menus)]
        n = len(cards)
        _, _, _, raw, edges, z = context[j]
        bias = np.asarray(edges) @ COEFS["strong"]
        with TemporaryDirectory() as tmp:
            c[5:7] = ["sweep", Path(tmp) / "fork", str(j)]
            e.update(SPIRE_FORK53="10", SPIRE_REPS53=str(REPS + 1))
            ref, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        if (
            ref["trace54"] != g["trace54"]
            or any(
                ref[k] != g[k] or arms[idx][k] != g[k]
                for k in ("won", "deck", "floor", "bosses")
            )
            or [x["fork"] for x in arms]
            != [[j, act, u, i, n] for u in range(REPS + 1) for i in range(n)]
            or any(x["retry"] or x["practice"] for x in arms)
        ):
            raise ValueError("failed factual replay")
        f = offset(g, j, False)
        if any(
            x["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f) for x in arms
        ):
            raise ValueError("different history")
        if any("cap" in x for x in arms):
            row["status"] = "cap"
        else:
            row.update(
                status="ok",
                act=act,
                floor=floor,
                take=[k == 17 for k, _ in cards],
                raw=raw,
                bias=bias.tolist(),
                scores=z,
                returns=np.array([pay(x, f) for x in arms[n:]])
                .reshape(REPS, n, len(FIELDS))
                .tolist(),
            )
            analyze(row)
    out.with_suffix(".tmp").write_text(encode(row))
    out.with_suffix(".tmp").replace(out)
    return row


def run(n):
    ROOT.mkdir(exist_ok=True)
    meta = {"actor": stamp("full"), "code": digest(Path(__file__)), "reps": REPS}
    with ProcessPoolExecutor(n) as pool:
        data = list(
            pool.map(
                collect,
                [(h, s, meta) for s in range(START, START + COUNT) for h in HEROES],
            )
        )
    out = {"source": meta, "heroes": {}}
    for h in HEROES:
        rows = [x for x in data if x["hero"] == h and x["status"] == "ok"]
        scores = [analyze(r) for r in rows]
        out["heroes"][h] = {
            "n": len(rows),
            "total": COUNT,
            "options": sum(len(r["take"]) for r in rows),
            "caps": sum(r["status"] == "cap" and r["hero"] == h for r in data),
            "deltas": {
                k: {j: paired([t[k][j] for t in scores]) for j in v}
                for k, v in scores[0].items()
            },
        }
    Path("results/graph70-panel.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
