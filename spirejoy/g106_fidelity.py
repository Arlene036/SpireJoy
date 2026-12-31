"""Assess independent combat on untouched, fixed teacher states. No rewards or updates."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g65_panel import paired
from g76_train import read_net
from g106_bank import HOLD, manifest
from g106_play import ARMS, CELLS, folder, stamp
from g106_train import extract
from v8_collect import digest

KEYS = ("practice", *CELLS)
FIELDS = ("kl", "top", "play_top", "entropy", "sharp")


def observations(z, y, m, kind):
    """Both distributions at T=1. Card ordering requires two eligible play options."""
    if z.shape != y.shape or m.shape != z.shape or (m.sum(1) < 2).any():
        raise ValueError("not a multi-option combat menu")
    p = z.double().masked_fill(~m, -1e7).log_softmax(1)
    q = y.double().masked_fill(~m, -1e7).log_softmax(1)
    if not torch.isfinite(p + q).all():
        raise ValueError("invalid score")
    play = m & ((kind == 1) | (kind == 2))
    top = p.masked_fill(~play, -1e7).argmax(1) == q.masked_fill(~play, -1e7).argmax(1)
    return torch.stack(
        (
            (p.exp() * (p - q)).sum(1),
            (p.argmax(1) == q.argmax(1)).double(),
            top.double().masked_fill(play.sum(1) < 2, float("nan")),
            -(q.exp() * q).sum(1),
            (q.exp().max(1).values >= 0.995).double(),
        ),
        dim=1,
    )


def summarize(rows):
    """Equal weight within each opening, then equal weight across openings."""
    groups = defaultdict(list)
    for ids, v in rows:
        groups[ids].append(v)
    out = {}
    for f, t in enumerate(FIELDS):
        a = []
        n = 0
        for seq in groups.values():
            v = np.asarray(seq)[:, :, f]
            valid = np.isfinite(v).all(1)
            if valid.any():
                n += int(valid.sum())
                a.append(v[valid].mean(0))
        if not a:
            continue
        x = np.stack(a)
        out[t] = {
            "menus": n,
            "openings": len(a),
            "means": dict(zip(KEYS, x.mean(0).tolist(), strict=True)),
            "diff": {
                k + "-" + j: paired(x[:, KEYS.index(k)] - x[:, KEYS.index(j)])
                for k, j in (
                    ("full", "control"),
                    ("full", "local"),
                    ("local", "control"),
                )
            },
        }
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    data = manifest(True)
    nets = [read_net(folder(ARMS[k])) for k in KEYS]
    out = {
        "actors": {k: stamp(k) for k in KEYS},
        "source": digest(Path(__file__)),
        "archive": digest(HOLD),
        "reader": digest(Path("g106_train.py")),
    }
    for h in HEROES:
        groups = defaultdict(list)

        def flush(items, groups=groups):
            b, e, z, m = batch([r[0] for _, r in items])
            if e.any() or not b.is_combat.all():
                raise ValueError("assisted student")
            matrix = torch.stack(
                [observations(z, net(b, e), m, b.cls_kind) for net in nets], dim=1
            ).numpy()
            for (s, (_, act, room, won, _)), metric in zip(items, matrix, strict=True):
                for key in (
                    "all",
                    "early" if act == 1 else "later",
                    "won" if won else "lost",
                    "room_" + room,
                ):
                    groups[key].append((s, metric))

        block = []
        for d in data:
            if d["hero"] != h:
                continue
            for r in extract(d):
                block.append((d["opening"], r))
                if len(block) == 96:
                    flush(block)
                    block = []
        if block:
            flush(block)
        out[h] = {k: summarize(v) for k, v in groups.items()}
        print(h, len(groups["all"]), flush=True)
    Path("results/graph106-fidelity.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
