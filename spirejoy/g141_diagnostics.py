"""Held-out single decisions. Every utility uses matched, self-play continuations."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import g138_model as model
import g140_train as fit
import g141_play as play
from g26_eval import encode
from g128_train import logits, unpack
from g134_diagnostics import aggregate
from g140_diagnostics import describe, paired_effect
from g141_rank import pairs
from g141_train import OUT
from v8_collect import digest


@torch.no_grad()
def predict(nets, data):
    for role in ("draft", "play", "prompt"):
        combat = role != "draft"
        rows = [v for v in data if v["family"] == role]
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            args, _, pad = unpack([v["case"] for v in batch])
            x, mask, pos, kind, e = args
            for key, (net, w) in nets.items():

                def project(
                    name,
                    link,
                    edge,
                    rank,
                    x=x,
                    pad=pad,
                    m=net,
                    mask=mask,
                    pos=pos,
                    kind=kind,
                    batch=batch,
                    combat=combat,
                ):
                    hidden = x if combat else model.inject(x, pos, edge, link)
                    z = logits(m, hidden, mask, pos, kind, rank, combat)
                    preds = z.double().masked_fill(pad, -1e7).softmax(1).numpy()
                    for t, p in zip(batch, preds, strict=True):
                        t.setdefault("dist", {})[name] = p[: len(t["p"])]

                wscale = 0.25 if role == "prompt" and key in play.NEW else 1.0
                project(key, w, e, wscale * e)
                if combat:
                    project(key + "_raw", w, e, e * 0)
                if key == "joint":
                    project("bare", w * 0, e * 0, e * 0)
                    if combat:
                        for gain in (0.1, 0.25, 0.5, 1.0):
                            project(str(gain), w, e, e * gain)
                    else:
                        project("mute", w * 0, e, e)
                        project("louder", 4 * w, e, e)
                        project("input", w, e, e * 0)
                        placebo = e.clone()
                        for j, l in enumerate(kind):
                            cards = l == 17
                            placebo[j, cards] = e[j, cards].roll(1, 0)
                        project("mismatch", w, placebo, e)
            for t in batch:
                d = t["dist"]
                if not np.allclose(d["guard"], t["p"], atol=2e-5, rtol=0):
                    raise ValueError("changed starting distribution")
                for k, h in [
                    ("joint", "combat" if combat else "build"),
                    ("control", "build" if combat else "combat"),
                ]:
                    if not np.array_equal(d[k], d[h]):
                        raise ValueError("changed unrelated tower")
                if combat and not np.array_equal(
                    d["joint"], d["0.25" if role == "prompt" else "1.0"]
                ):
                    raise ValueError("changed search weight")


def selection(rows, draft):
    c = Counter()
    for t in rows:
        edges = pairs(t["full"])
        if not len(edges):
            continue
        c["eligible"] += 1
        c["pairs"] += len(edges)
        a, b = edges.T
        rivals = a[b == t["p"].argmax()]
        if len(rivals):
            c["challenge"] += 1
            c["extreme"] += int(max(t["p"]) >= 0.995)
        pred = t["dist"]
        for key in [
            "guard",
            "control",
            "joint",
            "target",
            *(
                ["bare", "mute", "louder", "mismatch"]
                if draft
                else ["control_raw", "joint_raw"]
            ),
        ]:
            p = pred[key] if key != "target" else t["targets"]["full"].numpy()
            c[key + "_order"] += float(
                np.mean((p[a] > p[b]).astype(float) + 0.5 * (p[a] == p[b]))
            )
            if len(rivals):
                c[key + "_top"] += int(p.argmax() in rivals)
                c[key + "_mass"] += float(p[rivals].sum())
    return dict(c)


def summarize(data):
    out = {}
    groups = defaultdict(list)
    for t in data:
        groups[t["hero"] + "/" + t["family"]].append(t)
    for group, rows in groups.items():
        draft = rows[0]["family"] == "draft"
        effects = [("joint", "control"), ("joint", "guard"), ("joint", "bare")]
        effects += (
            [
                ("joint", "mute"),
                ("louder", "joint"),
                ("joint", "mismatch"),
                ("joint", "input"),
            ]
            if draft
            else [("joint_raw", "control_raw"), ("control", "control_raw")]
        )
        out[group] = {
            "coverage": describe(rows),
            "pressure": selection(rows, draft),
            "effects": {
                a + "-" + b: aggregate(
                    [(t["opening"], paired_effect(t, a, b)) for t in rows]
                )
                for a, b in effects
            },
        }
    return out


def main():
    torch.set_num_threads(1)
    models = {k: model.read(play.folder(play.ARMS[k])) for k in play.NAMES}
    used = set(play.TEST)
    files = [
        OUT,
        fit.OUT,
        "g140_train.py",
        "g140_diagnostics.py",
        "g141_rank.py",
        "g141_diagnostics.py",
        "g134_diagnostics.py",
        "g138_model.py",
        "g128_train.py",
    ]
    result = {"actors": {k: play.stamp(k) for k in play.NAMES}}
    for part in ("train", "hold"):
        data, err = fit.load(part, models["guard"][0])
        starts = {t["opening"] for t in data}
        if used.intersection(starts):
            raise ValueError("panel overlap")
        used.update(starts)
        predict(models, data)
        fit.label(data, json.loads(OUT.read_text())["scale"])
        groups = summarize(data)
        files.append(fit.bank.mark(part))
        result[part] = {"errors": err, "groups": groups}
        for k, g in groups.items():
            p = g["pressure"]
            print(
                part,
                k,
                p["challenge"],
                p["control_top"],
                p["joint_top"],
                g["effects"]["joint-control"]["stats"]["full"],
            )
    result["source"] = {str(p): digest(Path(p)) for p in files}
    Path("results/graph141-diagnostics.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
