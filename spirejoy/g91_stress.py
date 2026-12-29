"""Post-test diagnostics: action errors and opposite boss outcomes."""

from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from g26_eval import HEROES, encode
from g52_train import soft
from g53_audit import infer
from g65_panel import paired
from g91_audit import actor, sample
from g91_exam import ACTORS, CONTRASTS, read
from g91_play import KEYS, stamp
from v8_collect import digest

CHECKS = range(224300000, 224300016)


def battle_exceptions(xs, ys):
    if len(xs) != len(ys) or any(
        (x["opening"], x["menu"]) != (y["opening"], y["menu"])
        for x, y in zip(xs, ys, strict=True)
    ):
        raise ValueError("different encounters")
    changed = [
        (x, y) if x["clear"] else (y, x)
        for x, y in zip(xs, ys, strict=True)
        if x["clear"] != y["clear"]
    ]
    return {
        "n": len(xs),
        "flips": len(changed),
        "a_only": sum(
            x["clear"] and not y["clear"] for x, y in zip(xs, ys, strict=True)
        ),
        "b_only": sum(
            y["clear"] and not x["clear"] for x, y in zip(xs, ys, strict=True)
        ),
        "axes": {
            t: {
                "no_better": sum(x[t] <= y[t] for x, y in changed),
                "winner_minus_loser": paired([x[t] - y[t] for x, y in changed])
                if changed
                else None,
            }
            for t in ("proxy", "burst", "chain", "flow", "reuse")
        },
    }


def by_kind(row, p, q):
    """Contrasts on the same combat contexts. q is the common reference distribution."""
    kinds = np.array(row["cls_kind"])
    part = {
        "tv": float(0.5 * np.abs(p - q).sum()),
        "sharp": int(p.max() >= 0.995),
        "top_changed": int(p.argmax() != q.argmax()),
    }
    if np.isin(kinds, (1, 2)).any():
        play = np.isin(kinds, (1, 2))
        if (kinds == 3).any():
            part.update(stop_with_card=float(p[kinds == 3].sum()))
        if np.isin(kinds, (4, 5)).any():
            part.update(potion_with_card=float(p[np.isin(kinds, (4, 5))].sum()))
        if play.sum() >= 2:
            left = p[play] / p[play].sum()
            right = q[play] / q[play].sum()
            part.update(
                between_plays=float(0.5 * np.abs(left - right).sum()),
                play_changed=int(left.argmax() != right.argmax()),
            )
    return part


def probe(h):
    batch = [r for s in CHECKS for t, r in sample("prior", h, s) if t == "combat"]
    ref = [soft(r["logits"].astype(float)) for r in batch]
    out = {}
    for k in ("base", *KEYS):
        model = actor(k)
        raw = infer(model, batch, "off")
        values = defaultdict(list)
        for x, r, q in zip(raw, batch, ref, strict=True):
            if (
                k == "prior"
                and np.max(np.abs(x + r["edge"][:, 0] - r["logits"])) > 5e-4
            ):
                raise ValueError("failed teacher parity")
            for key, v in by_kind(r, soft(x.astype(float)), q).items():
                values[key].append(v)
        out[k] = {t: {"n": len(v), "mean": fmean(v)} for t, v in values.items()}
    choices = defaultdict(list)
    for r, q in zip(batch, ref, strict=True):
        for key, v in by_kind(r, q, q).items():
            choices[key].append(v)
    out["reference"] = {t: {"n": len(v), "mean": fmean(v)} for t, v in choices.items()}
    return out


def main():
    torch.set_num_threads(1)
    exams = {k: read(k) for k in ACTORS}
    result = {
        "source": digest(Path(__file__)),
        "openings": list(CHECKS),
        "panel": digest(Path("results/graph91-exam.json")),
        "actors": {k: stamp(k) for k in ("base", *KEYS)},
        "menus": {h: probe(h) for h in HEROES},
        "boss": {
            a + "-" + b: battle_exceptions(exams[a], exams[b]) for a, b in CONTRASTS
        },
    }
    Path("results/graph91-stress.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
