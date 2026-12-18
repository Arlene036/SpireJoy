"""Held-out actor interventions with frozen independent reward scoring."""

import gzip
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from g7_build import ADAPTER, BIN, WORK
from g7_controls import OUT, ROLES, STARTS
from g7_fit import features, graph
from kg_run import ROOT, digest, read, weights, write

ARMS = {
    "active": "embed7",
    "bare": "embed7",
    "rotate": "noise7",
    "misplaced": "embed7",
    "double": "embed7",
}


def model(key):
    path = ROOT / ARMS[key]
    if json.loads((path / "summary.json").read_text())["relation"] != digest(
        path / "relation.json"
    ):
        raise ValueError("stale relation")
    r = json.loads((path / "relation.json").read_text())
    if key == "double":
        r["scale"] *= 2
    if key == "bare":
        r["scale"] = 0.0
    if key == "misplaced":
        r["rotate"] = True
    return r


def check(key):
    path = OUT / key
    path.mkdir(exist_ok=True)
    r = model(key)
    write(path / "relation.json", r)
    write(
        path / "config.json",
        {
            "actors": list(map(digest, weights(ARMS[key]))),
            "starts": STARTS,
            "graph": digest(WORK / "examples/solo.json"),
            "sim": digest(BIN),
            "source": digest(ADAPTER),
            "adapter": digest(path / "relation.json"),
            "T": 1,
        },
    )
    return r


def audit(g, r):
    total = Counter()
    for (act, _, offers, c, idx), (i, deck, delta, raw, x, z) in zip(
        g["picks"], g["kg"], strict=True
    ):
        expected = features(deck, offers, act, r["rotate"])
        if (
            i != idx
            or not np.allclose(expected, x, rtol=0, atol=1e-6)
            or not np.allclose(np.subtract(z, raw), delta, atol=2e-6, rtol=1e-6)
        ):
            raise ValueError(("mismatched graph", idx, expected, x))
        before = int(np.argmax(raw))
        if np.argmax(z) != c or (not r["scale"] or not expected.any()) and z != raw:
            raise ValueError(("mismatched policy", idx))
        if len(offers) > 1:
            total.update(
                menus=1,
                exposed=int(expected.any()),
                changed=int(before != c),
                to_skip=int(offers[before][0] == 17 and offers[c][0] != 17),
                from_skip=int(offers[before][0] != 17 and offers[c][0] == 17),
            )
    return total


def episode(job):
    path, label, r, h, s = job
    name = path / f"{h}-{s}.gz"
    if name.is_file():
        audit(read(name)[0], r)
        return
    a, b, d = weights(label)
    raw = subprocess.check_output(
        [BIN, a, b, h, str(s), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_RELATION=str(path / "relation.json")),
    )
    g = json.loads(raw)
    audit(g, r)
    if g.get("cap") and g["won"]:
        raise ValueError("cap")
    tmp = name.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(name)
    print(path, h, s, g["won"], len(g["picks"]), flush=True)


def legacy(g):
    return {**g, "kg": [x[:4] for x in g["kg"]]}


def main():
    if json.loads((WORK / "examples/solo.json").read_text()) != graph():
        raise ValueError("graph version")
    plan = {k: check(k) for k in ARMS}
    zero = OUT / "zero"
    zero.mkdir(exist_ok=True)
    write(zero / "relation.json", plan["bare"])
    with ThreadPoolExecutor(11) as pool:
        list(
            pool.map(
                episode,
                [
                    (zero, "edgeplain", plan["bare"], h, s)
                    for h in ROLES
                    for s in STARTS[:2]
                ],
            )
        )
        for h in ROLES:
            for s in STARTS[:2]:
                name = f"{h}-{s}.gz"
                if legacy(read(zero / name)[0]) != read(OUT / "plain" / name)[0]:
                    raise ValueError("failed zero control")
        list(
            pool.map(
                episode,
                [
                    (OUT / k, label, plan[k], h, s)
                    for k, label in ARMS.items()
                    for s in STARTS
                    for h in ROLES
                ],
            )
        )
    for k in ARMS:
        check(k)


if __name__ == "__main__":
    main()
