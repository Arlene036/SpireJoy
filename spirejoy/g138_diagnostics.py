"""Assess terminal supply, the frozen search and graph before looking at test scores."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import g138_model as model
import g138_play as play
import g138_train as train
from g26_eval import HEROES, encode
from g120_fit import conflict
from g128_train import logits, unpack
from g134_diagnostics import aggregate, switched, tv
from g135_transfer import split_test
from v8_collect import digest


@torch.no_grad()
def predict(nets, data):
    for combat in (True, False):
        rows = [t for t in data if (t["role"] == "combat") == combat]
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            args, _, pad = unpack([t["case"] for t in batch])
            for k, (m, w) in nets.items():
                kind, e = args[-2:]

                def record(
                    key,
                    link,
                    edges,
                    rank,
                    args=args,
                    m=m,
                    combat=combat,
                    batch=batch,
                    pad=pad,
                ):
                    x, mask, pos, kind, _ = args
                    x0 = x if combat else model.inject(x, pos, edges, link)
                    z = logits(m, x0, mask, pos, kind, rank, combat)
                    y = z.double().masked_fill(pad, -1e7).softmax(1).numpy()
                    for t, r in zip(batch, y, strict=True):
                        t.setdefault("dist", {})[key] = r[: len(t["p"])]

                record(k, w, e, e)
                if k in ("guard", "joint"):
                    record(k + "0", w, e * 0, e * 0)
                if k == "joint" and not combat:
                    record("louder", 4 * w, e, e)
                    record("mute", 0 * w, e, e)
                    record("input_only", w, e, e * 0)
                    placebo = e.clone()
                    for i, row in enumerate(kind):
                        cards = row == 17
                        placebo[i, cards] = e[i, cards].roll(1, dims=0)
                    record("permuted", w, placebo, e)
            for t in batch:
                d = t["dist"]
                if not np.allclose(t["p"], d["guard"], atol=2e-5, rtol=0):
                    raise ValueError("off-policy reference")
                if combat:
                    if any(
                        not np.array_equal(d[a], d[b])
                        for a, b in (("context", "local"), ("joint", "bridge"))
                    ):
                        raise ValueError("unpaired towers")
                else:
                    other = t["case"][2].ne(17).numpy()
                    if any(
                        not np.allclose(d[a][other], d[b][other], atol=4e-6, rtol=0)
                        for a, b in (
                            ("joint", "input_only"),
                            ("joint0", "mute"),
                            ("guard", "guard0"),
                        )
                    ):
                        raise ValueError("fixed rank changed take mass")


def supply(t):
    w = t["win"]
    b = t["clear"]
    a = t["full"]
    dy = float(tv(t["targets"]["full"].numpy(), t["targets"]["single"].numpy()))
    return {
        "menus": 1,
        "actions": len(t["p"]),
        "continuations": w.size,
        "clears": int(b.sum()),
        "wins": int(w.sum()),
        "any_win": int(w.any()),
        "win_separates": int(np.ptp(w.mean(0)) > 0),
        "clear_separates": int(np.ptp(b.mean(0)) > 0),
        "full_separates": int(np.ptp(a.mean(0)) > 1e-8),
        "changed_target": int(dy > 1e-6),
        "changed_mass": dy,
    }


def compare(t, scale):
    d = t["dist"]
    q = t["full"]
    combat = t["role"] == "combat"
    pairs = [
        ("joint", "guard"),
        ("joint", "context"),
        ("bridge", "local"),
        ("joint", "joint0"),
        ("guard", "guard0"),
    ]
    if not combat:
        pairs.extend(
            [
                ("joint", "bridge"),
                ("context", "local"),
                ("joint", "mute"),
                ("louder", "joint"),
                ("joint", "input_only"),
                ("joint", "permuted"),
            ]
        )
    fit, other = split_test(q, d["guard"], scale)
    r = {"self": fit, "cross": other}
    for a, b in pairs:
        label = a + "-" + b + "/"
        r[label + "switch"] = switched(d[a], d[b])
        r[label + "tv"] = float(tv(d[a], d[b]))
        for key in ("full", "clear", "win", "quality"):
            r[label + key] = float((d[a] - d[b]) @ t[key].mean(0))
        if not combat:
            take = t["case"][2].eq(17).numpy()
            r[label + "take"] = float((d[a] - d[b])[take].sum())
            r[label + "abs_take"] = abs(r[label + "take"])
    for k in play.NAMES:
        r[k + "/sharp"] = int(d[k].max() >= 0.995)
    return r


def split(data, scales):
    counts = defaultdict(Counter)
    pool = defaultdict(list)
    for t in data:
        h, s = t["hero"], t["opening"]
        key = h + "/" + t["role"]
        sub = key + "/" + t["tag"]
        counts[sub].update(supply(t))
        score = compare(t, scales[t["role"]])
        pool[key].append((s, score))
        pool[sub].append((s, score))
        if t["role"] == "draft":
            d = t["dist"]
            c = conflict(
                t["case"][2].eq(17).numpy(),
                d["guard"],
                d["joint"],
                d["guard0"],
                d["input_only"],
                t["full"].mean(0),
            )
            if c:
                pool[h + "/active"].append((s, c))
    return {
        "supply": counts,
        "groups": {k: aggregate(rows) for k, rows in pool.items()},
    }


def main():
    torch.set_num_threads(1)
    inputs = json.loads(train.OUT.read_text())
    if inputs["inputs"] != train.origin():
        raise ValueError("changed training cohort")
    models = {k: model.read(play.folder(play.ARMS[k])) for k in play.NAMES}
    paths = (
        "g138_diagnostics.py",
        "g134_diagnostics.py",
        "g135_transfer.py",
        "g120_fit.py",
        "g65_panel.py",
        train.OUT,
        "g138_model.py",
        *[train.bosses.bank.mark(p) for p in ("train", "hold")],
        *[train.bank.mark(p) for p in ("train", "hold")],
    )
    out = {
        "source": {str(f): digest(Path(f)) for f in paths},
        "actors": {k: play.stamp(k) for k in play.NAMES},
    }
    for part in ("train", "hold"):
        data, errors = train.load(part, models["guard"][0])
        train.label(data, inputs["scale"])
        predict(models, data)
        out[part] = split(data, inputs["scale"])
        out[part]["errors"] = errors
        out[part]["bank"] = json.loads(train.bank.mark(part).read_text())["counts"]
        for h in HEROES:
            print(
                part,
                h,
                out[part]["groups"][h + "/combat"]["stats"]["joint-guard/full"],
            )
    Path("results/graph138-diagnostics.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
