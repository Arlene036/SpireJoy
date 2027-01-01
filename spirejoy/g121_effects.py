"""Contrast actual changes and split-stream attainable gains on the same menu."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g118_train import teacher
from g120_train import per_stream, replay, value
from g121_bank import BASE, FIELDS, KINDS, REPS, rows
from g121_entries import load
from g121_late import ARMS, NEW, folder
from g121_train import OUT as TRAIN
from v8_collect import digest

OUT = Path("results/graph121-effects.json")
KEYS = ("parent", "kl", *NEW, "off", "boost")


def bottleneck(r, tau, trained):
    """Across every menu, isolate robust, low-probability opportunities.

    The same action must beat the original distribution in every stream
    by at least .05. A retrospective diagnostic only, never a training label.
    """
    p = r["prob"].astype(float)
    y = per_stream(r["results"])
    win = (y - (y @ p)[:, None] > 0.05).all(0)
    rare = win & (p < 0.01)
    q = teacher(p, value(r["results"]), tau)
    logits = np.clip((value(r["results"]) - value(r["results"]).mean()) / tau, -2, 2)
    # Even the strongest allowed tilt cannot move more mass onto this set.
    m = p[rare].sum()
    bound = 0.2 * m + 0.8 * m * np.exp(4) / (1 - m + m * np.exp(4))
    if q[rare].sum() > bound + 1e-6 or not np.isfinite(logits).all():
        raise ValueError("bound exceeded")
    return {
        "repeatable": int(win.any()),
        "rare": int(rare.any()),
        "mass": m,
        "bound": bound,
        "target": q[rare].sum(),
        "trained": trained[rare].sum(),
    }


def crossfit(r, tau):
    """Fit on two new streams, evaluate on the third. One observation per opening."""
    p = r["prob"].astype(float)
    ys = r["results"]
    if ys.shape != (REPS, len(p), len(FIELDS)) or not np.isfinite(ys).all():
        raise ValueError("wrong continuations")
    tests = []
    for i in range(REPS):
        a = value(np.delete(ys, i, 0))
        b = per_stream(ys[i : i + 1])[0]
        q = teacher(p, a, tau)
        uniform = teacher(np.full_like(p, 1 / len(p)), a, tau)
        tests.append(
            [
                (q - p) @ per_stream(np.delete(ys, i, 0)).mean(0),
                (q - p) @ b,
                (uniform - p) @ b,
                abs(q - p).sum() / 2,
                float(q.argmax() != p.argmax()),
                (a - a.mean()) @ (b - b.mean()) / len(a),
            ]
        )
    return dict(
        zip(
            [
                "fit",
                "unseen",
                "flat_unseen",
                "teacher_tv",
                "teacher_flip",
                "covariance",
            ],
            np.mean(tests, 0).tolist(),
            strict=True,
        )
    )


def compare(r, p):
    other = "combat_only" if r["dtype"] == 10 else "build_only"
    if not np.allclose(p[other], p["parent"], atol=1e-6):
        raise ValueError("inactive tower drift")
    if r["dtype"] == 10 and not np.allclose(p["joint"], p["finals"], atol=1e-6):
        raise ValueError("combat adjustment changed draft")
    skip = r["cls_kind"] != 17
    if any(
        not np.allclose(p[k][skip], p["joint"][skip], atol=2e-6)
        for k in ("boost", "off")
    ):
        raise ValueError("graph changed a non-card action")
    y = r["results"].mean(0)
    out = {
        "peak": p["parent"].max(),
        "saturated": int(p["parent"].max() >= 0.995),
        "equal": int(np.ptp(value(r["results"])) < 1e-6),
    }
    for k, ref in (
        ("joint", "parent"),
        ("joint", "off"),
        ("boost", "joint"),
        ("joint", "kl"),
        ("finals", "joint"),
        ("finals", "no_win"),
    ):
        d = p[k] - p[ref]
        v = dict(zip(FIELDS, (d @ y).tolist(), strict=True))
        v.update(
            tv=abs(d).sum() / 2,
            flip=int(p[k].argmax() != p[ref].argmax()),
            score=d @ per_stream(r["results"]).mean(0),
        )
        out.update({f"{k}-{ref}/{key}": x for key, x in v.items()})
    return out


def evaluate(part):
    ledger = BASE / part / "complete.json"
    files = json.loads(ledger.read_text())["files"]
    data = list(rows(part))
    record = {"ledger": digest(ledger), "groups": {}}
    info = json.loads(TRAIN.read_text())["actors"]["joint"]["stats"]
    pop = load(part)
    for col, kind in enumerate(KINDS if part == "fresh" else (1,)):
        group = [r for r in data if r["dtype"] == kind]
        probs = []
        for k in KEYS:
            cfg = ARMS[k]
            net = read_net(folder(cfg))
            with torch.no_grad():
                net.edges.mul_(cfg.graph)
            ps, error = replay(net, group, k == "parent")
            if k == "parent":
                record[str(kind)] = error
            probs.append(ps)
        tau = info[str(kind)]["tau"]
        for h in HEROES:
            selected = [(r, j) for j, r in enumerate(group) if r["hero"] == h]
            codes = [c[col] for t, c in zip(pop, files, strict=True) if t["hero"] == h]
            if len(selected) + codes.count("none") + codes.count("cap") != len(
                codes
            ) or len({r["opening"] for r, _ in selected}) != len(selected):
                raise ValueError("cohort mismatch")
            estimates = []
            blockers = []
            finals_mass = 0.0
            wins = options = 0
            for r, i in selected:
                p = {k: ps[i] for k, ps in zip(KEYS, probs, strict=True)}
                estimates.append({**compare(r, p), **crossfit(r, tau)})
                blockers.append(bottleneck(r, tau, p["joint"]))
                finals_mass += bottleneck(r, tau, p["finals"])["trained"]
                wins += int(r["results"][:, :, FIELDS.index("won")].sum())
                options += len(r["prob"])
            record["groups"][f"{h}/{kind}"] = {
                "menus": len(selected),
                "finals_mass": float(finals_mass),
                "opportunity_totals": {
                    key: float(sum(z[key] for z in blockers)) for key in blockers[0]
                },
                "options": options,
                "fresh": REPS * options,
                "wins": wins,
                "none": codes.count("none"),
                "cap": codes.count("cap"),
                "estimates": {
                    k: paired([a[k] for a in estimates]) for k in estimates[0]
                },
            }
    return record


def report():
    return {
        "source": digest(Path(__file__)),
        "training": digest(TRAIN),
        **{part: evaluate(part) for part in ("fresh", "late", "boss")},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.write_text(encode(report()) + "\n")
