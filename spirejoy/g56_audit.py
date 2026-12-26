"""Test learned changes at fixed states, separating prior effects from weights."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g52_audit import ci
from g52_train import soft
from g53_audit import infer
from g55_bank import FIELDS
from g56_cross import verify
from g56_panel import PANEL, rows
from g56_play import info
from g56_policy import MID, STEPS, path
from g56_train import policy
from v8_collect import digest


def pair(data, left, right):
    items = []
    for r, l, z in zip(data, left, right, strict=True):
        diff = soft(l) - soft(z)
        items.append(
            [
                l.argmax() != z.argmax(),
                abs(diff).sum() / 2,
                *(diff @ r["returns"].mean(0)),
            ]
        )
    a = np.array(items)
    return {
        "n": len(data),
        "changed": int(a[:, 0].sum()),
        "tv": a[:, 1].mean(),
        "difference": {k: ci(x) for k, x in zip(FIELDS, a[:, 2:].T, strict=True)},
    }


def direction(signal, change):
    # Invariant to adding constants, e.g. the policy's overall location.
    x = signal - signal.mean()
    y = change - change.mean()
    if np.ptp(x) < 1e-5:
        return None
    if np.ptp(y) < 1e-5:
        return 0.0
    return float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))


def align(data, prior, delta, cards):
    cosines = []
    for r, a, b in zip(data, prior, delta, strict=True):
        if cards:
            mask = r["cls_kind"] == 17
            if mask.sum() < 2:
                continue
            a, b = a[mask], b[mask]
        d = direction(a, b)
        if d is not None:
            cosines.append(d)
    return {
        "n": len(cosines),
        "opposed": sum(x < 0 for x in cosines),
        "mean": ci(np.array(cosines)) if cosines else None,
    }


def read(arm, i):
    net = policy()
    net.load_state_dict(torch.load(path(arm, i) / "scratch.pt", weights_only=True))
    return net.eval()


def within(data, signal, bare):
    # Separate skip from card ranking. Use one observation per menu here.
    result = {}
    for label, cards in (("all", False), ("cards", True)):
        neural = [a - b for a, b in zip(bare["deep"], bare["blind"], strict=True)]
        target = align(data, signal, neural, cards)
        response = {}
        for i, key in enumerate(FIELDS):
            q = [r["returns"][:, :, i].mean(0) for r in data]
            response[key] = align(data, signal, q, cards)
        result[label] = {"deep_minus_blind": target, "returns": response}
    return result


def transfer(data):
    """Pick by one continuation, check against the other. A menu is the unit."""
    results = {}
    for key in ("win", "joy", "clear1", "clear3", "boss"):
        i = FIELDS.index(key)
        shifts = []
        for row in data:
            table = row["returns"]
            if table.shape != (2, row["n_classes"], len(FIELDS)):
                raise ValueError("expected two streams per option")
            cross = []
            for first, second in ((0, 1), (1, 0)):
                values = table[first, :, i]
                tied = values == values.max()
                alt = table[second]
                cross.append(
                    np.r_[
                        float(np.ptp(values) > 1e-8),
                        values.max() - values.mean(),
                        alt[tied].mean(0) - alt.mean(0),
                    ]
                )
            shifts.append(np.mean(cross, axis=0))
        a = np.array(shifts)
        results[key] = {
            "distinct": round(a[:, 0].sum() * 2),
            "draws": 2 * len(a),
            "fit": ci(a[:, 1]),
            "out": {k: ci(x) for k, x in zip(FIELDS, a[:, 2:].T, strict=True)},
        }
    return results


def abstention(data, scores):
    # For each menu compare skip against the trained distribution conditional
    # on taking a card. Never feed these estimates back into the actor.
    changes = []
    for i, row in enumerate(data):
        card = row["cls_kind"] == 17
        skip = row["cls_kind"] == 18
        if not (card.any() and skip.sum() == 1 and (card | skip).all()):
            continue
        q = row["returns"].mean(0)
        z = scores["off"][i]
        take = soft(z[card])
        gain = q[skip][0] - take @ q[card]
        p = [
            float(soft(scores[k][i])[skip][0])
            for k in ("start", "pre", "deep", "off", "blind_off")
        ]
        changes.append(np.r_[p, gain])
    a = np.array(changes)
    return {
        "n": len(a),
        "skip_probability": {
            k: ci(x)
            for k, x in zip(
                ("start", "pre", "deep", "off", "blind_off"), a[:, :5].T, strict=True
            )
        },
        "skip_minus_card": {k: ci(x) for k, x in zip(FIELDS, a[:, 5:].T, strict=True)},
        "better_joy": int((a[:, 6] > 1e-7).sum()),
        "worse_joy": int((a[:, 6] < -1e-7).sum()),
    }


def audit(data, models):
    cb = data[0]["is_combat"]
    bare = {
        k: [z.astype(float) for z in infer(m, data, "off")] for k, m in models.items()
    }
    if cb:
        signal = [x["bonus"].astype(float) for x in data]
    else:
        raw = infer(models["start"], data, "base")
        signal = [a - b for a, b in zip(raw, bare["start"], strict=True)]
    scores = {
        k: [a + b for a, b in zip(z, signal, strict=True)] for k, z in bare.items()
    }
    err = max(
        abs(z - r["logits"]).max() for z, r in zip(scores["start"], data, strict=True)
    )
    if err > 5e-4:
        raise ValueError(("inconsistent action probabilities", err))
    scores.update({"off": bare["deep"], "initial_off": bare["start"]})
    pairs = [
        ("pre", "start"),
        ("deep", "pre"),
        ("deep", "start"),
        ("deep", "wide"),
        ("off", "initial_off"),
        ("deep", "off"),
    ]
    if not cb:
        for k in ("gain", "rotate"):
            scores[k] = [z.astype(float) for z in infer(models["deep"], data, k)]
            pairs.append((k, "deep"))
    # Blind was trained without KG. Cross on the same state with the
    # same combat prior or, for draft, switch the graph on and off.
    pairs.extend([("deep", "blind"), ("off", "blind_off")])
    scores["blind_off"] = bare["blind"]
    if not cb:
        pairs.append(("blind", "blind_off"))
    change = {}
    for k in ("pre", "deep", "wide", "blind"):
        delta = [a - b for a, b in zip(bare[k], bare["start"], strict=True)]
        change[k] = {"all": align(data, signal, delta, False)}
        if not cb:
            change[k]["cards"] = align(data, signal, delta, True)
    stats = {}
    for k, values in scores.items():
        p = [soft(x) for x in values]
        stats[k] = {
            "entropy": np.mean([-(v * np.log(v.clip(1e-15))).sum() for v in p]),
            "extreme": sum(float(v.max() >= 0.995) for v in p),
        }
        if not cb:
            stats[k]["skip"] = np.mean(
                [v[r["cls_kind"] == 18].sum() for v, r in zip(p, data, strict=True)]
            )
    return {
        "n": len(data),
        "actions": sum(r["n_classes"] for r in data),
        "trajectories": sum(len(r["returns"]) * r["n_classes"] for r in data),
        "wins": int(sum(r["returns"][:, :, 0].sum() for r in data)),
        "error": float(err),
        "alignment": change,
        "abstention": None if cb else abstention(data, scores),
        "transfer": transfer(data),
        "contrast": within(data, signal, bare),
        "policies": stats,
        "paired": {a + "-" + b: pair(data, scores[a], scores[b]) for a, b in pairs},
    }


def main():
    torch.set_num_threads(1)
    meta = {k: info(k) for k in ("victory", "deep", "wide")}
    if len({encode(v["weights"]["0"]) for v in meta.values()}) != 1:
        raise ValueError("mismatched random init")
    verify()
    meta["blind"] = info("blind")
    models = {
        k: read(a, i)
        for k, a, i in [
            ("start", "deep", 0),
            ("pre", "deep", MID),
            ("deep", "deep", STEPS),
            ("wide", "wide", STEPS),
            ("blind", "blind", STEPS),
        ]
    }
    panel = PANEL / "complete.json"
    data = list(rows())
    files = json.loads(panel.read_text())["files"]
    report = {
        "panel": digest(panel),
        "exclusions": Counter(x for x in files if x in ("cap", "none")),
        "weights": {k: v["tensors"] for k, v in meta.items()},
    }
    for h in HEROES:
        report[h] = {}
        for kind in ("combat", "draft"):
            study = audit(
                [r for r in data if r["hero"] == h and r["kind"] == kind], models
            )
            report[h][kind] = study
            print(h, kind, study["n"], study["alignment"]["deep"], flush=True)
    Path("results/graph56-audit.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
