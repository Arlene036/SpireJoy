"""Restore every omitted nontrivial combat decision for a controlled follow-up.

One bounded shard per opening, separate from the immutable fit. No evaluation
games, human choices, short forks or forced moves are allowed in this cache.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from loom_cache import cache_path, encode, hashes, inputs
from loom_trial import ROOT
from prism_collect import COMBAT_TEMP, verify
from switch_fit import restore
from v9_collect import digest, read
from v9_data import decode

FULL = ROOT / "combat"


def omitted(rows, start, selected):
    decisions = {
        r["index"]
        for r in rows
        if r["index"] >= start and r["is_combat"] and r["n_classes"] > 1
    }
    if not selected <= decisions or any(
        not rows[i]["sample"] or rows[i]["index"] != i for i in decisions
    ):
        raise ValueError("forced, repeated or out-of-range combat")
    return np.array(sorted(decisions - selected), dtype=int)


def shard(model, role, s, paths, root):
    original = cache_path(role, s, root)
    with np.load(original, allow_pickle=False) as d:
        if hashes(paths) != d["hashes"].tolist():
            raise ValueError("source changed")
        selected = set(d["idx"][d["route"] == 2].tolist())
    dest = FULL / original.name
    stamp = [digest(original), digest(Path(__file__))]
    if dest.exists():
        with np.load(dest, allow_pickle=False) as d:
            if d["stamp"].tolist() != stamp:
                raise ValueError("changed cache")
            return (
                len(selected),
                len(d["idx"]),
                int(d["tokens"].sum()),
                dest.stat().st_size,
            )
    games = read(paths[0])[int(root is not None) :]
    rows = list(decode(paths[1]))
    idx = omitted(rows, games[0]["start"], selected)
    if not len(idx):
        raise ValueError("no omitted points in shard")
    group = np.searchsorted([g["end"] for g in games], idx, side="right")
    heated = {i for g in games for i in g["heated"]}
    states = np.memmap(paths[2], dtype=[("tower", "<u4"), ("h", "<f4", 256)], mode="r")
    if not np.all(states["tower"][idx] == 1) or not all(
        games[j]["start"] <= i < games[j]["end"]
        for i, j in zip(idx, group, strict=True)
    ):
        raise ValueError("changed route or episode")
    data = encode(model, rows, idx)
    tmp = dest.with_suffix(".part.npz")
    np.savez(
        tmp,
        stamp=stamp,
        idx=idx,
        game=group,
        route=np.full(len(idx), 2),
        temp=np.array([COMBAT_TEMP if i in heated else 1 for i in idx], np.float32),
        state=states["h"][idx],
        logit=np.concatenate([rows[i]["logits"] for i in idx]),
        action=np.array([rows[i]["a"] for i in idx]),
        **data,
    )
    tmp.replace(dest)
    return len(selected), len(idx), len(data["x"]), dest.stat().st_size


def main():
    import torch

    torch.set_num_threads(2)
    verify()
    model, _ = restore()
    FULL.mkdir(exist_ok=True)
    total = Counter()
    for child in (False, True):
        for row in inputs(child):
            original, added, tokens, size = shard(model.eval(), *row)
            total.update(
                shards=1,
                sampled=original,
                restored=added,
                extra_tokens=tokens,
                bytes=size,
            )
            print(dict(total), flush=True)
    if total["sampled"] != 13572:
        raise ValueError("wrong sample")
    (FULL / "summary.json").write_text(json.dumps(total, indent=2) + "\n")


if __name__ == "__main__":
    main()
