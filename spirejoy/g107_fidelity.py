"""Assess independent combat on untouched, fixed teacher states. No rewards or updates."""

from collections import defaultdict
from pathlib import Path

import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g76_train import read_net
from g106_bank import HOLD, manifest
from g106_errors import aggregate, breakdown
from g106_fidelity import KEYS as ORIGINAL
from g106_fidelity import observations, summarize
from g106_play import CELLS as ORIGINAL_CELLS
from g106_train import extract
from g107_play import ARMS, CELLS, folder, stamp
from v8_collect import digest

KEYS = ("practice", *CELLS)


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
    if KEYS != ORIGINAL or CELLS != ORIGINAL_CELLS:
        raise ValueError("analysis columns")
    errors = {**out, "actors": {k: stamp(k) for k in CELLS}}
    for h in HEROES:
        groups = defaultdict(list)

        by_start = defaultdict(list)

        def flush(items, groups=groups, by_start=by_start):
            b, e, z, m = batch([r[0] for _, r in items])
            if e.any() or not b.is_combat.all():
                raise ValueError("assisted student")
            scores = [net(b, e) for net in nets]
            detail = torch.stack(
                [breakdown(z, y, m, b.cls_kind) for y in scores[1:]], 1
            ).numpy()
            for (opening, _), record in zip(items, detail, strict=True):
                by_start[opening].append(record)
            matrix = torch.stack(
                [observations(z, y, m, b.cls_kind) for y in scores], dim=1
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
        errors[h] = aggregate(by_start)
        print(h, len(groups["all"]), flush=True)
    Path("results/graph107-errors.json").write_text(encode(errors) + "\n")
    Path("results/graph107-fidelity.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
