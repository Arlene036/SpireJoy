"""Cache only training suffixes. Verify every intervention against a full replay."""

import gzip
import json
import subprocess
from pathlib import Path

import numpy as np

import junction_collect as first
import tandem_collect as exp
from canopy_data import suffix_indices
from echo_observe import BINARY, sequences, validate_game
from flux_observe import original
from junction_data import write
from loom_cache import encode
from prism_cache import stream
from prism_forks import audit_trajectory
from relay_cache import model_for, paths, wait_for
from rise_replay import actions
from v9_collect import ROLES, digest, read
from v9_data import decode

CACHE = exp.ROOT / "cache"
INDEX = exp.ROOT / "index.json"


def capture(path, parent, children):
    """Only observed states enter the external scorer. Recovery must be lossless."""
    hero, seed = path.stem.split("-")
    moves = actions(path.with_suffix(".bin"), children[-1]["end"])
    batch = "".join(
        json.dumps(x) + "\n" for x in sequences([parent], children, moves, True)
    )
    out = subprocess.check_output(
        [BINARY, "replay", hero, seed], input=batch, text=True
    )
    raw = []
    for g, line in zip(children, out.splitlines(), strict=True):
        fresh = json.loads(line)
        snapshots = {
            k: {f: b[f] for f in ("strength", "opening_index")}
            for k, b in fresh["bosses"].items()
        }
        validate_game(g, fresh, snapshots)
        raw.append(line)
    for name, lines in (("train", raw[:12]), ("test", raw[12:])):
        dest = CACHE / (path.stem + "-" + name + ".gz")
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))
        tmp.replace(dest)


def audit(key, idx, model, timeout):
    role, opening = key.split("-")
    s = int(opening)
    path = exp.OUT / (key + ".gz")
    wait_for(path, timeout)
    logs, block = paths("binary", role, s)
    natural, *games = read(path)
    (parent,) = read(logs[0])
    if original(natural) != parent:
        raise ValueError("different sampling parent")
    for p in logs[1:]:
        with (exp.OUT / p.name).open("rb") as f:
            if f.read(p.stat().st_size) != p.read_bytes():
                raise ValueError("different input or policy")
    ((act, _, options, action, _),) = [p for p in parent["picks"] if p[-1] == idx]
    width = len(options)
    if width != 4 or len(games) != first.TRIALS * width:
        raise ValueError("incomplete continuation")
    with np.load(block, allow_pickle=False) as d:
        (slot,) = np.flatnonzero(d["idx"] == idx)
        size = len(d["idx"])
        if (d["route"][slot], d["temp"][slot], d["action"][slot], d["n"][slot]) != (
            0,
            2.5,
            action,
            width,
        ):
            raise ValueError("invalid natural menu")
    rows = list(decode(path.with_suffix(".bin")))
    hidden = np.memmap(
        path.with_suffix(".bin.h"),
        mode="r",
        dtype=[("tower", "<u4"), ("h", "<f4", 256)],
    )
    rng = s ^ (0x9ABA60F if role == "Silent" else 0x1EDC344)
    flows = stream(rng ^ 0x41ED7AC5)
    it = iter(rows)
    audit_trajectory(parent, it, rng)
    end = parent["end"]
    for rep in range(first.TRIALS):
        state = next(flows)
        for a in range(width):
            g = games[width * rep + a]
            if g["fork"] != [idx, act, rep, a, width] or g["start"] != end:
                raise ValueError("inconsistent fork")
            audit_trajectory(g, it, state)
            end = g["end"]
    if len(rows) != len(hidden) or len(rows) != end or next(it, None) is not None:
        raise ValueError("incomplete tensor archive")
    split = width * first.TRAIN_REPS
    train = games[:split]
    i, j, k, t = suffix_indices(rows, train, s, ROLES.index(role))
    if not np.array_equal(hidden["tower"][i], k == 2):
        raise ValueError("different tower")
    dest = CACHE / (key + ".npz")
    stamp = [digest(Path(__file__)), digest(path), digest(block), digest(exp.PLAN)]
    if dest.exists():
        with np.load(dest, allow_pickle=False) as data:
            if data["stamp"].tolist() != stamp or not np.array_equal(i, data["idx"]):
                raise ValueError("stale cache")
    else:
        temp = dest.with_suffix(".tmp.npz")
        np.savez(
            temp,
            stamp=stamp,
            idx=i,
            game=j,
            route=k,
            temp=t,
            state=hidden["h"][i],
            logit=np.concatenate([rows[a]["logits"] for a in i]),
            action=np.array([rows[a]["a"] for a in i]),
            **encode(model, rows, i),
        )
        temp.replace(dest)
    meta = {
        "key": key,
        "idx": idx,
        "index": int(slot),
        "size": size,
        "n": width,
        "act": act,
        "factual": digest(logs[0]),
        "block": stamp[2],
        "cache": digest(dest),
        "games": stamp[1],
        "decisions": len(i),
    }

    capture(path, natural, games)
    return {
        **meta,
        "wins": [int(g["won"]) for g in train],
        "events": digest(CACHE / (key + "-train.gz")),
    }


def load():
    data = json.loads(INDEX.read_text())
    if data["sources"] != [digest(Path(__file__)), digest(BINARY), digest(exp.PLAN)]:
        raise ValueError("stale audit")
    for m in data["menus"]:
        k = m["key"]
        if (
            digest(CACHE / (k + ".npz")) != m["cache"]
            or digest(CACHE / (k + "-train.gz")) != m["events"]
            or digest(exp.OUT / (k + ".gz")) != m["games"]
        ):
            raise ValueError("fork cache changed")
    return data["menus"]


def generate():
    import torch

    torch.set_num_threads(2)
    CACHE.mkdir(exist_ok=True)
    roots = exp.schedule()
    expected = [
        "sweep",
        *map(digest, [first.PROGRAM, *exp.actors("binary")]),
        list(exp.OPENINGS),
    ]
    if (
        json.loads((exp.OUT / "config.json").read_text()) != expected
        or json.loads((exp.OUT / "roots.json").read_text()) != roots
    ):
        raise ValueError("wrong rollout policy or positions")
    model = model_for("binary")
    entries = []
    for k, i in sorted(roots.items(), key=lambda t: t[0].split("-")[::-1]):
        m = audit(k, i, model, 1800)
        entries.append(m)
        print(k, len(entries), m["decisions"], flush=True)
    write(
        INDEX,
        {
            "sources": [digest(Path(__file__)), digest(BINARY), digest(exp.PLAN)],
            "menus": entries,
        },
    )
    print("verified", len(load()))


if __name__ == "__main__":
    generate()
