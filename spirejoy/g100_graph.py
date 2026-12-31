"""Test the marginal value of graph advice against matched downstream outcomes."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g69_policy import policy
from g97_nav import probabilities
from g100_audit import actor
from g100_fresh import BEGIN, INDEX, jobs, load
from g100_play import settings, stamp
from g100_probes import METRICS, metrics
from v8_collect import digest


def advice(job):
    _, h, s, _, _, cut = job
    c, e = settings("cold", h, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_STREAM=str(102100001 + s - BEGIN))
    g = json.loads(execute(c, e).stdout)
    if g["trace54"][: len(cut)] != cut:
        raise ValueError("different prefix")
    return next(x[4] for x in g["kg"] if x[0] == len(cut))


def trace(n):
    rows = [r for r in load() if r["depth"] == 10]
    tasks = [j for j in jobs() if j[4] == 10]
    with ThreadPoolExecutor(n) as pool:
        for r, j, edge in zip(rows, tasks, pool.map(advice, tasks), strict=True):
            if (
                r["opening"] != j[2]
                or len(edge) != r["n_classes"]
                or len(j[5]) != r["index"]
            ):
                raise ValueError("misaligned menu")
            r["edge"] = edge
    return rows


def predict(rows, k, gain):
    net = actor(k)
    net.edges.mul_(gain)
    return probabilities(
        lambda b, e: policy(net, b, e, "split")[0],
        rows,
        verify=(k == "fixed" and gain == 1),
    )


def difference(rows, a, b):
    effects = []
    flips = 0
    mass = []
    for r, p, q in zip(rows, a, b, strict=True):
        if not r["returns"][:, :, 6].all():
            continue
        cards = r["cls_kind"] == 17
        if abs(p[cards].sum() - q[cards].sum()) > 2e-5:
            raise ValueError("take mass changed")
        effects.append((p - q) @ metrics(r["returns"]).mean(0))
        flips += int(p.argmax() != q.argmax())
        mass.append(float(abs(p - q).sum() / 2))
    if len({r["opening"] for r in rows}) != len(rows):
        raise ValueError("expected one draft per opening")
    return {
        "n": len(effects),
        "flips": flips,
        "tv": paired(mass),
        "outcomes": {
            k: paired(v) for k, v in zip(METRICS, np.stack(effects).T, strict=True)
        },
    }


def effect(rows, k):
    ps = {a: predict(rows, k, a) for a in (0, 1, 4)}
    return {f"{i}-{j}": difference(rows, ps[i], ps[j]) for i, j in [(1, 0), (4, 1)]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        rows = trace(int(sys.argv[1]))
        keys = sys.argv[2:] or ["fixed", "terminal", "soon", "full"]
        out = {
            "source": digest(Path(__file__)),
            "prefixes": digest(INDEX),
            "actors": {k: stamp(k) for k in keys},
        }
        for h in HEROES:
            out[h] = {k: effect([r for r in rows if r["hero"] == h], k) for k in keys}
        p = Path(
            "runs/g100/preview.json" if sys.argv[2:] else "results/graph100-graph.json"
        )
        p.write_text(encode(out) + "\n")
