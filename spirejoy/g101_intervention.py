"""Replay only the search at fixed hands. Pair every change with common fork outcomes."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g53_screen import execute
from g56_policy import offset
from g65_panel import paired
from g69_policy import policy
from g90_opportunities import prob
from g97_nav import probabilities
from g100_fresh import INDEX, jobs, load
from g100_graph import trace
from g100_probes import METRICS, metrics
from g101_audit import actor
from g101_play import BASE, TEST, settings, stamp
from v8_collect import digest

SALTS = (0, 101370, 101371, 101372)
PAIRS = (
    ("trial", "fixed"),
    ("full", "trial"),
    ("back", "fixed"),
    ("full", "back"),
    ("full", "fixed"),
    ("full_net", "fixed_net"),
    ("fixed", "fixed_net"),
    ("full", "full_net"),
)
OUT = BASE / "search.json"
ARMS = ("fixed", "trial")


def replay(task):
    job, k, salt = task
    _, h, s, _, _, cut = job
    j = len(cut)
    c, e = settings(k, h, s, False)
    e.update(
        SPIRE_PREFIX62=json.dumps(cut),
        SPIRE_TRAIL54="1",
        SPIRE_SCHEDULE54=json.dumps([[j, salt, 65]]),
    )
    if not salt:
        e["SPIRE_CHECK51"] = "1"
    g = json.loads(execute(c, e).stdout)
    v = g["probes51"][0]
    if (
        v[0] != j
        or g["trace54"][:j] != cut
        or g["restart62"] != j
        or v[3] not in (1, 2)
    ):
        raise ValueError("different hand")
    return offset(v[5]).tolist()


def meta():
    return {
        "source": digest(Path(__file__)),
        "roots": digest(INDEX),
        "actors": {k: stamp(k) for k in ARMS},
        "salts": list(SALTS),
    }


def prepare(n):
    tasks = [(j, k, s) for j in jobs() if j[4] == 1 for k in ARMS for s in SALTS]
    with ThreadPoolExecutor(n) as pool:
        rows = list(pool.map(replay, tasks))
    OUT.write_text(encode(dict(meta(), offsets=rows)) + "\n")


def contrast(rows, a, b):
    if len({r["opening"] for r in rows}) != len(rows):
        raise ValueError("duplicate opening")
    flips = []
    tv = []
    gains = []
    for r, x, y in zip(rows, a, b, strict=True):
        if not r["returns"][:, :, 6].all():
            continue
        if not all(
            np.isclose(v.sum(), 1.0) and len(v) == r["n_classes"] for v in (x, y)
        ):
            raise ValueError("invalid distribution")
        flips.append(int(x.argmax() != y.argmax()))
        tv.append(abs(x - y).sum() / 2)
        gains.append((x - y) @ metrics(r["returns"]).mean(0))
    return {
        "n": len(flips),
        "flips": sum(flips),
        "tv": paired(tv),
        "outcomes": {
            k: paired(v) for k, v in zip(METRICS, np.stack(gains).T, strict=True)
        },
    }


def battles(rows, idx):
    ref = json.loads(OUT.read_text())
    records = iter(ref.pop("offsets"))
    if ref != meta():
        raise ValueError("changed teacher")
    scores = [
        {k: np.asarray([next(records) for s in SALTS]) for k in ARMS} for r in rows
    ]
    if next(records, None) is not None or idx != [
        (r["opening"], r["index"]) for r in rows
    ]:
        raise ValueError("mismatched hands")
    raw = {k: probabilities(actor(k), rows) for k in ("full", "fixed")}
    report = {}
    for h in [*HEROES, "both"]:
        ix = [i for i, r in enumerate(rows) if h in ("both", r["hero"])]
        part = [rows[i] for i in ix]
        p = {}
        variance = {}
        for name, w, t in (
            ("fixed", "fixed", "fixed"),
            ("trial", "fixed", "trial"),
            ("full", "full", "trial"),
            ("back", "full", "fixed"),
        ):
            batch = [
                [prob(np.log(raw[w][i].clip(1e-35)) + logit) for logit in scores[i][t]]
                for i in ix
            ]
            p[name] = [v[0] for v in batch]
            p[w + "_net"] = [raw[w][i] for i in ix]
            variance[name] = paired(
                [
                    np.mean(
                        [float(a.argmax() != b.argmax()) for a, b in combinations(v, 2)]
                    )
                    for v in batch
                ]
            )
        report[h] = {
            "draw_sensitive": variance,
            "contrasts": {a + "-" + b: contrast(part, p[a], p[b]) for a, b in PAIRS},
        }
    return report


def drafts(rows):
    result = {}
    for h in HEROES:
        part = [r for r in rows if r["hero"] == h]
        p = {}
        for key in ["fixed", "full", "off", "boost"]:
            net = actor(key)
            p[key] = probabilities(
                lambda b, e, net=net: policy(net, b, e, "split")[0],
                part,
                verify=key == "fixed",
            )
        for k in ["off", "boost"]:
            for v, x, y in zip(part, p["full"], p[k], strict=True):
                if abs((x - y)[v["cls_kind"] == 17].sum()) > 2e-5:
                    raise ValueError("changed total take mass")
        result[h] = {
            a + "-" + b: contrast(part, p[a], p[b])
            for a, b in (("full", "fixed"), ("full", "off"), ("boost", "full"))
        }
    return result


def report(n):
    rows = load()
    if {r["opening"] for r in rows} & set(TEST):
        raise ValueError("test overlap")
    out = dict(
        meta(),
        reader=digest(Path("g100_graph.py")),
        search=digest(OUT),
        trained=stamp("full"),
    )
    out["battle"] = battles(
        [r for r in rows if r["depth"] == 1],
        [(j[2], len(j[-1])) for j in jobs() if j[4] == 1],
    )
    out["draft"] = drafts(trace(n))
    out["fork_runs"] = sum(r["returns"].shape[0] * r["n_classes"] for r in rows)
    Path("results/graph101-intervention.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        {"prepare": prepare, "report": report}[sys.argv[1]](int(sys.argv[2]))
