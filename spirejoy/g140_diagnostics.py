"""Held-out single decisions. Every utility uses matched, self-play continuations."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import g138_model as model
import g140_play as play
import g140_train as fit
from g26_eval import encode
from g128_train import logits, unpack
from g134_diagnostics import aggregate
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

                wscale = (
                    0.25 if role == "prompt" and key in ("joint", "bridge") else 1.0
                )
                project(key, w, e, wscale * e)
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
                if role != "prompt" and not np.array_equal(d["joint"], d["context"]):
                    raise ValueError("changed unrelated choice")
                if combat and not np.array_equal(d["context"], d["1.0"]):
                    raise ValueError("inconsistent search")
                if role == "prompt" and not np.array_equal(d["joint"], d["0.25"]):
                    raise ValueError("inconsistent prompt search")


def paired_effect(t, key, ref):
    d = t["dist"]
    a, b = d[key], d[ref]
    result = {
        v: float((a - b) @ t[v].mean(0))
        for v in ("quality", "clear", "three", "win", "passed", "full")
    }
    result.update(
        switch=int(a.argmax() != b.argmax()),
        tv=float(abs(a - b).sum() * 0.5),
        saturation=float(a.max() >= 0.995) - float(b.max() >= 0.995),
    )
    return result


def independent(t, key):
    # Never define a preferred option using the same stream used to evaluate it.
    values = np.stack(
        [t[k] for k in ("quality", "clear", "three", "passed", "full")], axis=-1
    )
    out = []
    for learn, test in [(slice(2), slice(2, 4)), (slice(2, 4), slice(2))]:
        estimates = t[key][learn].mean(0)
        ties = estimates == max(estimates)
        shift = ties / ties.sum() - t["p"]
        out.append(shift @ values[test].mean(0))
    return dict(
        zip(
            ("quality", "clear", "three", "passed", "full"),
            np.mean(out, axis=0).tolist(),
            strict=True,
        )
    )


def describe(rows):
    counts = Counter()
    for t in rows:
        counts.update(
            menus=1,
            trials=t["win"].size,
            wins=int(t["win"].sum()),
            with_win=int(t["win"].any()),
        )
        for field in ("clear", "quality", "three", "passed", "win", "full"):
            counts[field] += int(np.ptp(t[field].mean(0)) > 1e-8)
    return counts


def summarize(data):
    out = {}
    groups = defaultdict(list)
    for t in data:
        groups[t["hero"] + "/" + t["family"]].append(t)
    for group, rows in groups.items():
        draft = rows[0]["role"] == "draft"
        effects = [
            ("joint", "context"),
            ("joint", "guard"),
            ("joint", "bridge"),
            ("context", "local"),
            ("joint", "bare"),
        ]
        effects += (
            [
                ("joint", "mute"),
                ("louder", "joint"),
                ("joint", "mismatch"),
                ("joint", "input"),
            ]
            if draft
            else [(str(x), "bare") for x in (0.1, 0.25, 0.5, 1.0)]
        )
        report = {
            "coverage": describe(rows),
            "pressure": pressure(rows) if "targets" in rows[0] else None,
        }
        report["effects"] = {
            a + "-" + b: aggregate(
                [(t["opening"], paired_effect(t, a, b)) for t in rows]
            )
            for a, b in effects
        }
        report["selection"] = {
            k: aggregate([(t["opening"], independent(t, k)) for t in rows])
            for k in ("quality", "single", "full")
        }
        if not draft:
            report["response"] = {
                k: aggregate(
                    [
                        (
                            t["opening"],
                            dict(
                                extreme=int(t["dist"][k].max() >= 0.995),
                                **{
                                    v: float(t["dist"][k] @ t[v].mean(0))
                                    for v in ("quality", "clear", "three", "full")
                                },
                            ),
                        )
                        for t in rows
                    ]
                )
                for k in ("bare", "0.1", "0.25", "0.5", "1.0")
            }
        out[group] = report
    return out


def pressure(rows):
    # Summarize the bottleneck conditional on agreement of the two groups of simulations.
    # This is descriptive. Never reuse the selected subgroup to estimate policy value.
    stats = Counter()
    for t in rows:
        f = t["full"]
        p = t["p"]
        a = int(p.argmax())
        halves = f.reshape(2, 2, len(p)).mean(1)
        advantages = np.min(halves - halves[:, a : a + 1], 0)
        m = advantages > 0.05
        stats["menus"] += 1
        stats["extreme"] += int(max(p) >= 0.995)
        if not m.any():
            continue
        y = t["targets"]["full"].numpy()
        q = t["dist"]["context"]
        j = t["dist"]["joint"]
        stats.update(
            rivals=1,
            extreme_rivals=int(max(p) >= 0.995),
            target_flip=int(m[y.argmax()]),
            context_flip=int(m[q.argmax()]),
            joint_flip=int(m[j.argmax()]),
            prior_mass=float(p[m].sum()),
            target_mass=float(y[m].sum()),
            context_mass=float(q[m].sum()),
            joint_mass=float(j[m].sum()),
        )
    return stats


def panel(data):
    # Class 6 only means a selection over items. Never assume a discard
    # unless the event stream establishes it.
    groups = defaultdict(list)
    for t in data:
        label = t["hero"] + "/" + t["family"] + "/"
        groups[label + "act" + str(t["tag"])].append(t)
        if t["family"] == "prompt":
            groups[label + ("items" if (t["case"][2] == 6).all() else "other")].append(
                t
            )
    out = {}
    for group, rows in groups.items():
        out[group] = {
            "counts": describe(rows),
            "search": aggregate(
                [(t["opening"], paired_effect(t, "joint", "context")) for t in rows]
            ),
            "future": aggregate(
                [(t["opening"], paired_effect(t, "joint", "bridge")) for t in rows]
            ),
            "selection": {
                k: aggregate([(t["opening"], independent(t, k)) for t in rows])
                for k in ("quality", "single", "full")
            },
        }
    return out


def main():
    torch.set_num_threads(1)
    models = {k: model.read(play.folder(play.ARMS[k])) for k in play.NAMES}
    part = "hold"
    data, errors = fit.load(part, models["guard"][0])
    train = {s for _, _, s, *_ in fit.bank.jobs("train")}
    if any(t["opening"] in train or t["opening"] in play.TEST for t in data):
        raise ValueError("leakage")
    predict(models, data)
    fit.label(data, json.loads(fit.OUT.read_text())["scale"])
    bank = json.loads(fit.bank.mark(part).read_text())
    d = {
        "actors": {k: play.stamp(k) for k in play.NAMES},
        "errors": errors,
        "counts": bank["counts"],
        "groups": summarize(data),
        "source": {
            str(p): digest(Path(p))
            for p in (
                fit.OUT,
                fit.bank.mark(part),
                "g140_diagnostics.py",
                "g134_diagnostics.py",
                "g140_train.py",
                "g138_model.py",
                "g128_train.py",
            )
        },
    }
    Path("results/graph140-diagnostics.json").write_text(encode(d) + "\n")
    Path("results/graph140-diagnostics-panel.json").write_text(
        encode({"source": d["source"], "groups": panel(data)}) + "\n"
    )
    for k, g in d["groups"].items():
        print(k, g["coverage"], g["effects"]["joint-guard"]["stats"]["full"])


if __name__ == "__main__":
    main()
