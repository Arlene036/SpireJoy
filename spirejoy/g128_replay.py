"""At a frozen offer change the pick distribution, future combat, or both."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import g128_data as data
import g128_play as play
from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g127_return import per_stream
from joyrm.post127 import evaluate
from v8_collect import digest
from v9_data import decode

ROOT = data.BASE / "new_combat"
OUT = Path("results/graph128-cross.json")
MARK = ROOT / "complete.json"


def source():
    return {
        str(p): digest(Path(p))
        for p in (
            data.mark("hold"),
            data.BIN,
            "g128_replay.py",
            "g128_data.py",
            "g128_play.py",
            "g127_return.py",
            "joyrm/post127.py",
            "g120_train.py",
            "g65_panel.py",
            *[play.folder(play.ARMS[k]) / "scratch.pt" for k in ("parent", *play.NEW)],
            play.folder(play.ARMS["combat_only"]) / "combat.e2ew",
        )
    }


def change_combat(cmd, env):
    # Preserve every setting, build parameter, and navigation decision rule.
    c = cmd.copy()
    c[2] = play.folder(play.ARMS["combat_only"]) / "combat.e2ew"
    return execute(c, env)


def trial(job):
    p = ROOT / (data.path(job).stem + ".json")
    if p.exists():
        return digest(p)
    s = data.readfile(data.path(job))
    if s["status"] != "complete":
        return s["status"]
    _, h, seed = job
    row = data.thaw(s["row"])
    j, n, idx = row["index"], s["n"], s["at"]
    with TemporaryDirectory() as tmp:
        filename = Path(tmp) / "trace"
        base = data.trace(h, seed, filename)
        test = next(r for r in decode(filename) if r["index"] == j)
        if any(not np.array_equal(v, row[k]) for k, v in test.items()):
            raise ValueError("wrong held state")
        prefix = base["trace54"][:j]
        ys = []
        cap = 0
        for rep in range(data.REPS):
            arms = []
            for a in range(n):
                cut = [*prefix, [10, a, n]]
                if a == row["a"] and rep == 0:
                    old = data.trace(h, seed, filename, cut, rep)
                    if evaluate(old["bosses"], idx, old["won"], 1) != s["ys"][rep][a]:
                        raise ValueError("unchanged arm not reproducible")
                with patch.object(data, "execute", change_combat):
                    new = data.trace(h, seed, filename, cut, rep)
                if any(
                    new["bosses"][str(i)] != base["bosses"][str(i)] for i in range(idx)
                ):
                    raise ValueError("different history")
                if "cap" in new:
                    cap += 1
                    continue
                arms.append(evaluate(new["bosses"], idx, new["won"], 1))
            ys.append(arms)
    doc = {"caps": cap, "ys": ys if not cap else None}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(encode(doc))
    tmp.replace(p)
    return digest(p)


def collect(n):
    ROOT.mkdir(exist_ok=True, parents=True)
    original = source()
    f = ROOT / "origin.json"
    if f.exists() and json.loads(f.read_text()) != original:
        raise ValueError("stale replay")
    f.write_text(encode(original))
    hashes = []
    with ProcessPoolExecutor(n) as pool:
        for i, x in enumerate(pool.map(trial, data.jobs("hold")), 1):
            hashes.append(x)
            if i % 32 == 0:
                print("paired", i, flush=True)
    if original != source():
        raise ValueError("input drift")
    MARK.write_text(encode({"source": original, "hashes": hashes}))


def factorial(p, q, x, y):
    # x and y are vectors of per-option outcomes with old and new combat.
    return {
        "pick": float((q - p) @ x),
        "combat": float(p @ (y - x)),
        "both": float(q @ y - p @ x),
        "interaction": float((q - p) @ (y - x)),
        "combat_given_pick": float(q @ (y - x)),
    }


def metrics(probs, original, changed):
    p = probs["parent"]
    q = probs["joint"]
    out = {}

    def objectives(y):
        a = per_stream(y).mean(0)
        b = np.array(y).mean(0)
        return {
            "first": b[:, 0],
            "three": b[:, 1],
            "progress": a[:, 0],
            "joint": a[:, 1],
            "win": b[:, 6],
            "pass": b[:, 7],
        }

    old, new = objectives(original), objectives(changed)
    for name, v in old.items():
        vals = factorial(p, q, v, new[name])
        for k, x in vals.items():
            out[name + "/" + k] = x
    for a, b in (
        ("joint", "joint0"),
        ("joint4", "joint"),
        ("joint", "parent"),
        ("joint0", "parent0"),
        ("joint", "survival"),
    ):
        diff = probs[a] - probs[b]
        prefix = a + "-" + b + "/"
        out[prefix + "flip"] = int(probs[a].argmax() != probs[b].argmax())
        out[prefix + "tv"] = float(abs(diff).sum() / 2)
        out[prefix + "joint"] = float(diff @ new["joint"])
        out[prefix + "progress"] = float(diff @ new["progress"])
    return out


def score():
    import torch

    from g76_train import read_net
    from g120_train import replay

    torch.set_num_threads(1)
    doc = json.loads(MARK.read_text())
    if doc["source"] != source():
        raise ValueError("changed inputs")
    items = []
    counts = {h: Counter() for h in HEROES}
    for job, s, code in zip(
        data.jobs("hold"), data.records("hold"), doc["hashes"], strict=True
    ):
        h = job[1]
        if s["status"] != "complete":
            if code != s["status"]:
                raise ValueError("different coverage")
            counts[h][code] += 1
            continue
        p = ROOT / (data.path(job).stem + ".json")
        if digest(p) != code:
            raise ValueError("different paired data")
        doc2 = json.loads(p.read_text())
        counts[h]["options"] += s["n"]
        if doc2["caps"]:
            counts[h]["censored_new"] += 1
            continue
        r = data.thaw(s["row"])
        r["prob"] = np.array(s["prob"])
        items.append((h, r, s["ys"], doc2["ys"]))
        counts[h]["menus"] += 1
    probs = {}
    err = 0.0
    with torch.no_grad():
        for k in ("joint", "survival", "parent", "build_only", "combat_only"):
            for scale in (
                [0, 1, 4] if k == "joint" else [0, 1] if k == "parent" else [1]
            ):
                net = read_net(play.folder(play.ARMS[k]))
                net.edges.mul_(scale)
                name = k + ("" if scale == 1 else str(scale))
                probs[name], gap = replay(
                    net, [x[1] for x in items], k == "parent" and scale == 1
                )
                err = max(err, gap)
    out = {
        "source": source() | {str(MARK): digest(MARK)},
        "coverage": counts,
        "error": err,
        "heroes": {},
    }
    for a, b in (("joint", "build_only"), ("parent", "combat_only")):
        if any(
            not np.array_equal(x, y) for x, y in zip(probs[a], probs[b], strict=True)
        ):
            raise ValueError("tower contamination")
    for h in HEROES:
        rows = [
            metrics({k: v[i] for k, v in probs.items()}, x, y)
            for i, (g, _, x, y) in enumerate(items)
            if g == h
        ]
        out["heroes"][h] = {k: paired([v[k] for v in rows]) for k in rows[0]}
    return out


if __name__ == "__main__":
    collect(int(sys.argv[1]))
    OUT.write_text(encode(score()) + "\n")
