"""Out-of-archive diagnostics for combat state predictions, split by time in fight."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from g26_eval import HEROES, encode
from g26_model import batch
from g76_train import read_net
from g106_bank import manifest
from g106_train import extract
from g108_labels import AXES, LABELS, VALID, read
from g108_play import home, stamp
from g108_train import NEW, with_state
from v8_collect import digest

TARGETS = ("clear", *AXES)


def episodes(meta, feedback):
    """One row per encounter. A prefix can start mid-run."""
    keys = {}
    for _, act, room, win, i in meta["tags"]:
        key = (meta["hero"], act, room)
        if keys.setdefault(i, key) != key or (
            feedback[i] is not None and feedback[i][0] != win
        ):
            raise ValueError("misaligned room")
    if keys.keys() != feedback.keys():
        raise ValueError("missing episode")
    return {i: (key, feedback[i]) for i, key in keys.items() if feedback[i] is not None}


def priors(train):
    """A constant per hero, act and room, fitted with each training battle counted once."""
    labels = read()
    groups = defaultdict(list)
    for meta in train:
        for key, y in episodes(meta, labels.pop(meta["stream"])).values():
            groups[key].append(y)
    if labels:
        raise ValueError("unknown training run")
    return {key: np.mean(x, axis=0) for key, x in groups.items()}


def scores(records):
    """The same battles are counted at entry, exit and in a pooled per-decision metric."""
    out = {}
    for timing in ("entry", "pooled", "exit"):
        rows = []
        for seq in records:
            if timing == "pooled":
                rows.extend(seq)
            else:
                rows.append(seq[0 if timing == "entry" else -1])
        if not rows:
            raise ValueError("empty evaluation")
        mat = np.array(rows)
        y = mat[:, 0]
        item = {"decisions": len(rows), "battles": len(records)}
        for j, axis in enumerate(TARGETS):
            item[axis] = {"observed": float(y[:, j].mean())}
            for k, p in enumerate(("room", "local", "full"), 1):
                if p == "local" and j:
                    continue
                v = mat[:, k, j]
                item[axis][p] = {
                    "mean": float(v.mean()),
                    "mse": float(((v - y[:, j]) ** 2).mean()),
                }
        out[timing] = item
    return out


def load_head(k):
    head = nn.Linear(32, 4)
    path = home(k) / "critic.pt"
    end = json.loads((home(k) / "train.jsonl").read_text().splitlines()[-1])
    if digest(path) != end["transfer"]["feedback108"]["critic"]:
        raise ValueError("wrong head")
    head.load_state_dict(torch.load(path, weights_only=True))
    return read_net(home(k) / "step152"), head.eval()


@torch.inference_mode()
def validate(train, valid, models):
    base = priors(train)
    labels = read(True)
    if {x["opening"] for x in train} & {x["opening"] for x in valid}:
        raise ValueError("validation overlap")
    groups = defaultdict(list)
    pending = []

    def flush():
        b, e, *_ = batch([r for r, _ in pending])
        if e.any() or not b.is_combat.all():
            raise ValueError("unexpected context")
        predictions = [
            head(with_state(net, b, e)[1]).sigmoid().numpy() for net, head in models
        ]
        for (_, entry), p, q in zip(pending, *predictions, strict=True):
            entry.extend((p, q))
        pending.clear()

    for m in valid:
        rooms = episodes(m, labels[m["stream"]])
        items = defaultdict(list)
        for r, _, _, _, idx in extract(m):
            if idx not in rooms:
                continue
            key, y = rooms[idx]
            row = [y, base[key]]
            items[idx].append(row)
            pending.append((r, row))
            if len(pending) >= 128:
                flush()
        if items.keys() != rooms.keys():
            raise ValueError("missing menu")
        for idx, v in items.items():
            h, a, _ = rooms[idx][0]
            for g in ("all", "late" if a > 1 else "early"):
                groups[h, g].append(v)
    if pending:
        flush()
    return {
        h: {g: scores(groups[h, g]) for g in ("all", "early", "late")} for h in HEROES
    }


def main():
    torch.set_num_threads(1)
    train, valid = manifest(False), manifest(True)
    models = [load_head(k) for k in NEW]
    out = {
        "source": digest(Path(__file__)),
        "labels": digest(LABELS),
        "validation": digest(VALID),
        "heads": {k: digest(home(k) / "critic.pt") for k in NEW},
        "actors": {k: stamp(k) for k in NEW},
        "heroes": validate(train, valid, models),
    }
    Path("results/graph108-prediction.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
