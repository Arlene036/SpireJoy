"""Rebuild the combat sample from exactly the same behavior streams as Loom.

Only training decisions with more than one legal alternative enter the batch.
Keep trajectories on disk and combine them in bounded chunks. The training
order is deterministic. Gradients are accumulated over the complete sample.
"""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

import loom_full
from loom_cache import cache_path, inputs
from loom_data import prepare
from loom_fit import validate as previous
from loom_reward import Loom
from prism_collect import COMBAT_TEMP
from prism_data import crossfit
from v9_collect import ROLES, digest, read
from v9_data import decode

ROOT = Path("runs/span")


def partition(rows, start, sampled, restored):
    """An exact disjoint union, including multiplicity and order within a file."""
    for indices in (sampled, restored):
        if len(indices) and (np.diff(indices) <= 0).any():
            raise ValueError("duplicate or unordered index")
    expected = loom_full.omitted(rows, start, set(sampled.tolist()))
    if not np.array_equal(expected, restored):
        raise ValueError("partial or overlapping restoration")


def compare(d, rows, games):
    """Match selected actions, options and temperature to the immutable behavior log."""
    idx = d["idx"]
    mask = d["route"] == 2
    if not mask.any():
        return
    end = [g["end"] for g in games]
    hot = {i for g in games for i in g["heated"]}
    ids = idx[mask]
    which = np.searchsorted(end, ids, side="right")
    # Gameplay within each intervention starts after the forced option.
    if not np.array_equal(which, d["game"][mask]) or not all(
        games[j]["start"] <= i < games[j]["end"]
        for i, j in zip(ids, which, strict=True)
    ):
        raise ValueError("incorrect terminal target")
    chosen = [rows[i] for i in ids]
    options = np.repeat(mask, d["n"])
    if (
        not np.array_equal(d["n"][mask], [r["n_classes"] for r in chosen])
        or not np.array_equal(
            d["temp"][mask], [COMBAT_TEMP if i in hot else 1 for i in ids]
        )
        or not np.array_equal(d["action"][mask], [r["a"] for r in chosen])
        or not np.array_equal(
            d["logit"][options], np.concatenate([r["logits"] for r in chosen])
        )
        or not np.array_equal(
            d["kind"][options], np.concatenate([r["cls_kind"] for r in chosen])
        )
    ):
        raise ValueError("different behavior")


def metadata(role, seed, paths, root):
    child = root is not None
    source = cache_path(role, seed, root)
    missing = loom_full.FULL / source.name
    games = read(paths[0])[int(child) :]
    rows = list(decode(paths[1]))
    rule = Loom(role)
    labels = np.array([rule.terms(g)[:2] for g in games])
    with (
        np.load(source, allow_pickle=False) as base,
        np.load(missing, allow_pickle=False) as extra,
    ):
        if extra["stamp"].tolist() != [
            digest(source),
            digest(Path(loom_full.__file__)),
        ] or not np.all(extra["route"] == 2):
            raise ValueError("stale combat cache")
        sampled = base["idx"][base["route"] == 2]
        partition(rows, games[0]["start"], sampled, extra["idx"])
        for d in (base, extra):
            compare(d, rows, games)
        n = len(extra["idx"])
        return (
            {
                "state": extra["state"],
                "target": labels[extra["game"]],
                "child": np.full(n, child),
                "hero": np.full(n, ROLES.index(role)),
                "fold": np.full(n, seed % 4),
            },
            missing,
            len(sampled),
        )


def center(x):
    """Same fold, character, route and trajectory weighting as the sampled fit."""
    values = np.empty_like(x["target"], dtype=float)
    weight = np.zeros(len(values))
    for hero in range(len(ROLES)):
        m = x["hero"] == hero
        y = x["target"][m]
        residual = y - crossfit(x["state"][m], x["fold"][m], y)
        values[m] = residual / np.maximum(1e-6, np.sqrt(np.mean(residual**2, axis=0)))
        for child, mass in ((False, 0.7), (True, 0.3)):
            keep = m & (x["child"] == child)
            if not keep.any():
                raise ValueError("missing trajectory type")
            weight[keep] = mass / keep.sum() / len(ROLES)
    if not np.isclose(weight.sum(), 1) or not np.isfinite(values).all():
        raise ValueError("invalid advantages")
    return values, weight


def unpack(path, adv, weights):
    """Restore rows in the audited file order. All alternatives stay together."""
    with np.load(path, allow_pickle=False) as d:
        x, h, a, pos, kind, z, temp = (
            d[k] for k in ("x", "state", "action", "pos", "kind", "logit", "temp")
        )
        o = np.r_[0, d["n"].cumsum()]
        t = np.r_[0, d["tokens"].cumsum()]
        if not (
            len(h) == len(adv) == len(weights) == len(t) - 1 == len(o) - 1
            and t[-1] == len(x)
            and o[-1] == len(z) == len(pos) == len(kind)
        ):
            raise ValueError("broken row offsets")
    for i in range(len(a)):
        p = slice(o[i], o[i + 1])
        yield {
            "x": x[t[i] : t[i + 1]],
            "kind": kind[p],
            "at": pos[p],
            "z": z[p],
            "state": h[i],
            "action": a[i],
            "route": 2,
            "temp": temp[i],
            "adv": adv[i],
            "weight": weights[i],
            "pair": None,
        }


class Stream:
    def __init__(self, fixed):
        self.fixed = fixed
        self.chunks = []

    def write(self, folder, rows):
        import torch

        from loom_batches import collate

        rows.sort(key=lambda r: len(r["x"]))
        chunk = folder / f"chunk-{len(self.chunks)}.pt"
        packed = [collate(rows[i : i + 48], None) for i in range(0, len(rows), 48)]
        torch.save(packed, chunk)
        self.chunks.append(chunk)
        rows.clear()

    def __iter__(self):
        import torch

        yield from self.fixed
        for p in self.chunks:
            yield from torch.load(p, weights_only=True, mmap=True)


def batches(folder):
    from loom_batches import pack

    rows, info = prepare()
    for key in ("binary", "loom"):
        old = previous(key)["training"]
        if any(old[k] != v for k, v in info.items()):
            raise ValueError("unmatched sample")
    combat = [r for r in rows if r["route"] == 2]
    stream = Stream(pack([r for r in rows if r["route"] != 2]))
    del rows
    summary = json.loads((loom_full.FULL / "summary.json").read_text())
    blocks = [
        {
            k: np.asarray([r[k] for r in combat])
            for k in ("state", "target", "child", "hero", "fold")
        }
    ]
    stamp = sha256()
    parts = []
    count = 0
    for child in (False, True):
        for args in inputs(child):
            meta, path, n = metadata(*args)
            count += n
            blocks.append(meta)
            parts.append((path, len(meta["hero"])))
            stamp.update(bytes.fromhex(digest(path)))
        print("audited", len(parts), "shards", count, "sampled", flush=True)
    if (
        len(parts) != summary["shards"]
        or count != len(combat)
        or count != summary["sampled"]
        or sum(v for _, v in parts) != summary["restored"]
    ):
        raise ValueError("coverage mismatch")
    all_rows = {k: np.concatenate([d[k] for d in blocks]) for k in blocks[0]}
    del blocks
    adv, weights = center(all_rows)
    info["full_combat"] = {
        "hash": stamp.hexdigest(),
        "original": count,
        "restored": len(adv) - count,
        "total": len(adv),
        "by_source": {
            role: [
                int(((all_rows["hero"] == j) & (all_rows["child"] == child)).sum())
                for child in (False, True)
            ]
            for j, role in enumerate(ROLES)
        },
    }
    del all_rows
    for i, r in enumerate(combat):
        r.update(adv=adv[i], weight=weights[i])
    fixed = pack_with_combat(stream, combat)
    cursor = count
    current = []
    for path, n in parts:
        current.extend(
            unpack(path, adv[cursor : cursor + n], weights[cursor : cursor + n])
        )
        cursor += n
        if len(current) >= 4096:
            fixed.write(folder, current)
    if current:
        fixed.write(folder, current)
    if cursor != len(adv):
        raise ValueError("lost training decisions")
    return fixed, info


def pack_with_combat(stream, combat):
    from loom_batches import collate

    combat.sort(key=lambda r: len(r["x"]))
    stream.fixed.extend(
        collate(combat[i : i + 48], None) for i in range(0, len(combat), 48)
    )
    return stream
