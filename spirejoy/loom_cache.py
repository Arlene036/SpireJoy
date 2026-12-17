"""Cache frozen token sequences. Keep whole legal sets on sampled screens."""

import json
from pathlib import Path

import numpy as np

from loom_trial import ROOT
from prism_cache import files, verify_draws
from prism_collect import COMBAT_TEMP, DRAFT_TEMP, TRAIN, verify
from prism_collect import ROOT as SOURCE
from prism_forks import BINARY, audit, schedule
from switch_fit import restore
from v9_collect import ROLES, digest, read
from v9_data import decode

SHARDS = ((0, 3), (3, 9), (9, 15), (15, 21))
PROBS = (1.0, 1 / 4, 1 / 16)


def inputs(child=False):
    if not child:
        for s in TRAIN:
            for role in ROLES:
                yield role, s, files(role, s)[1], None
        return
    for a, b in SHARDS:
        folder = SOURCE / "continuations" / f"{a}-{b - 1}"
        if json.loads((folder / "summary.json").read_text())["program"] != digest(
            BINARY
        ):
            raise ValueError("wrong observer")
        for key, i in schedule(range(a, b)).items():
            role, s = key.split("-")
            yield role, int(s), [folder / p.name for p in files(role, int(s))[1]], i


def cache_path(role, s, root):
    return ROOT / "cache" / f"{role}-{s}-{'natural' if root is None else 'suffix'}.npz"


def hashes(paths):
    return list(map(digest, [*paths, Path(__file__)]))


def sample(rows, games, seed, hero):
    view = []
    for j, g in enumerate(games):
        rng = np.random.default_rng([seed, hero, j, 597])
        hot = set(g["heated"])
        for i in range(g["start"], g["end"]):
            r = rows[i]
            if r["index"] != i or not r["sample"]:
                raise ValueError("unexpected forced row")
            k = 2 if r["is_combat"] else int(r["dtype"] != 10)
            if rng.random() < PROBS[k] and r["n_classes"] > 1:
                temp = COMBAT_TEMP if i in hot else (DRAFT_TEMP if k == 0 else 1.0)
                view.append((i, j, k, temp))
    return np.array(view).T


def encode(model, rows, idx):
    import torch

    from v8_model import pack

    net = model.base
    x = [None] * len(idx)
    pos = [None] * len(idx)
    kind = [None] * len(idx)
    order = sorted(range(len(idx)), key=lambda j: rows[idx[j]]["n_tok"])
    with torch.no_grad():
        for first in range(0, len(order), 24):
            ix = order[first : first + 24]
            b = pack([rows[idx[j]] for j in ix])
            z = net.embed(b.cat, b.cont, b.sec, b.pool_t, b.pool_ok, b.pool_cnt)
            for block in net.blocks[:3]:
                z = block(z, (~b.pad)[:, None, None, :])
            for m, j in enumerate(ix):
                r = rows[idx[j]]
                n = r["n_classes"]
                x[j] = z[m, ~b.pad[m]].numpy().copy()
                pos[j] = b.cls_pos[m, :n].numpy().copy()
                kind[j] = b.cls_kind[m, :n].numpy().copy()
    return {
        "x": np.concatenate(x),
        "pos": np.concatenate(pos),
        "kind": np.concatenate(kind),
        "tokens": np.array(list(map(len, x))),
        "n": np.array(list(map(len, pos))),
    }


def cache(model, role, s, paths, root):
    dest = cache_path(role, s, root)
    config = hashes(paths)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as d:
            if d["hashes"].tolist() != config:
                raise ValueError("cache invalid")
        return
    path, bin_path, h = paths
    games = read(path)
    rows = list(decode(bin_path))
    states = np.memmap(h, dtype=[("tower", "<u4"), ("h", "<f4", 256)], mode="r")
    if len(states) != len(rows) or games[-1]["end"] != len(rows):
        raise ValueError("truncated features")
    if root is None:
        (g,) = games
        verify_draws(role, s, rows, g)
    else:
        audit(role, s, root, path.parent)
        games = games[1:]
    idx, j, k, temp = sample(rows, games, s, ROLES.index(role))
    idx = idx.astype(int)
    data = encode(model, rows, idx)
    tmp = dest.with_suffix(".part.npz")
    np.savez(
        tmp,
        hashes=config,
        idx=idx,
        game=j.astype(int),
        route=k.astype(int),
        temp=temp.astype(np.float32),
        state=states["h"][idx],
        logit=np.concatenate([rows[i]["logits"] for i in idx]),
        action=np.array([rows[i]["a"] for i in idx]),
        **data,
    )
    tmp.replace(dest)
    print(dest, len(idx), len(data["x"]), flush=True)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    verify()
    (ROOT / "cache").mkdir(exist_ok=True)
    model, _ = restore()
    for child in [False, True]:
        for row in inputs(child):
            cache(model.eval(), *row)
