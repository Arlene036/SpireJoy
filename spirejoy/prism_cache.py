"""Verify the complete behavior stream and cache final-projection inputs."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from prism_collect import COMBAT_TEMP, DRAFT_TEMP, PERIOD, ROOT, TRAIN, verify
from stride_data import validate_natural
from switch_fit import restore
from v9_collect import ROLES, digest, read
from v9_data import decode

ROUTES = ("draft", "build", "combat")
MASK = (1 << 64) - 1


def stream(state):
    while True:
        state = (state + 0x9E3779B97F4A7C15) & MASK
        x = state
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
        yield x ^ (x >> 31)


def draw(logits, r):
    u = (r >> 11) / float(1 << 53)
    top = max(logits)
    e = [math.exp(float(x) - float(top)) for x in logits]
    total = sum(e)
    for j, v in enumerate(e):
        u -= v / total
        if u < 0:
            return j
    return len(e) - 1


def verify_draws(role, s, rows, g):
    state = s ^ (0x9ABA60F if role == "Silent" else 0x1EDC344)
    rng = stream(state)
    heat_rng = stream(state ^ 0xA27D87B6CA14233)
    hot = []
    temperatures = []
    routes = []
    for i, r in enumerate(rows):
        if i != r["index"] or not r["sample"] or draw(r["logits"], next(rng)) != r["a"]:
            raise ValueError(f"unreproducible draw at {i}")
        route = 2 if r["is_combat"] else int(r["dtype"] != 10)
        if route == 2 and next(heat_rng) % PERIOD == 0:
            hot.append(i)
            temp = COMBAT_TEMP
        else:
            temp = DRAFT_TEMP if route == 0 else 1.0
        routes.append(route)
        temperatures.append(temp)
    if g["heated"] != hot or len(g["fights_at_decision"]) != len(rows):
        raise ValueError("exposure mismatch")
    return np.array(routes), np.array(temperatures, dtype=np.float32)


def last_hidden(model, rows, combat):
    import torch

    from v8_model import pack

    b = pack(rows)
    head = model.base.head_combat if combat else model.base.head_ooc
    stored = []
    hook = head.register_forward_pre_hook(lambda _, args: stored.append(args))
    try:
        z, _, state = model(b, combat)
    finally:
        hook.remove()
    ((option, hidden, kind),) = stored
    x = torch.nn.functional.silu(
        head.opt(option) + head.kind(kind) + head.state(hidden)[:, None, :]
    )
    return x, z, state


def encode(model, rows, states, routes, temperatures):
    import torch

    errors = [0.0, 0.0]
    # Keep every alternative of every non-forced decision in its original order.
    idx = np.array([i for i, r in enumerate(rows) if r["n_classes"] > 1], dtype=int)
    sizes = np.array([rows[i]["n_classes"] for i in idx])
    offsets = np.r_[0, sizes.cumsum()]
    x = np.empty((offsets[-1], 256), np.float32)
    logit = np.empty(offsets[-1], np.float32)
    with torch.no_grad():
        for which in (False, True):
            order = sorted(
                [j for j, i in enumerate(idx) if (routes[i] == 2) == which],
                key=lambda j: rows[idx[j]]["n_tok"],
            )
            for u in range(0, len(order), 24):
                indices = order[u : u + 24]
                subset = [rows[idx[j]] for j in indices]
                feature, z, h = last_hidden(model, subset, which)
                for m, j in enumerate(indices):
                    i = idx[j]
                    a = rows[i]
                    part = slice(offsets[j], offsets[j + 1])
                    x[part] = feature[m, : sizes[j]].numpy()
                    logit[part] = a["logits"]
                    check = z[m, : sizes[j]].numpy() / temperatures[i]
                    for q, diff in enumerate(
                        (check - logit[part], h[m].numpy() - states["h"][i])
                    ):
                        err = float(np.max(np.abs(diff)))
                        if not math.isfinite(err) or err > 0.003:
                            raise ValueError(f"behavior activation mismatch {i}: {err}")
                        errors[q] = max(errors[q], err)
    return {
        "idx": idx,
        "offsets": offsets,
        "logit": logit,
        "x": x,
        "state": states["h"][idx],
        "route": routes[idx],
        "temp": temperatures[idx],
        "action": np.array([rows[i]["a"] for i in idx]),
        "errors": np.array(errors),
    }


def files(role, s):
    dest = ROOT / "cache" / f"{role}-{s}.npz"
    src = ROOT / "train" / f"{role}-{s}"
    return dest, [src.with_suffix(e) for e in (".gz", ".bin", ".bin.h")]


def cache(model, role, s):
    dest, (path, inputs, h) = files(role, s)
    config = list(map(digest, (path, inputs, h)))
    if dest.exists():
        with np.load(dest, allow_pickle=False) as d:
            if d["hashes"].tolist() != config:
                raise ValueError("stale cache")
        return
    (game,) = read(path)
    rows = list(decode(inputs))
    states = np.memmap(h, dtype=[("tower", "<u4"), ("h", "<f4", 256)], mode="r")
    validate_natural(game, {r["index"]: r for r in rows}, states)
    if len(rows) != len(states):
        raise ValueError("missing natural decisions")
    route, temp = verify_draws(role, s, rows, game)
    data = encode(model, rows, states, route, temp)
    tmp = dest.with_suffix(".pending.npz")
    np.savez(tmp, hashes=np.array(config), **data)
    tmp.replace(dest)
    print(
        "cached",
        role,
        s,
        len(rows),
        len(data["idx"]),
        len(data["x"]),
        data["errors"],
        flush=True,
    )


def prepare(wait, limit):
    import torch

    torch.set_num_threads(2)
    (ROOT / "cache").mkdir(exist_ok=True)
    config = verify(ready=False)
    inputs = {
        "rollout": config,
        "program": digest(Path(__file__)),
        "temp": [DRAFT_TEMP, COMBAT_TEMP, PERIOD],
    }
    record = ROOT / "cache/config.json"
    if record.exists() and json.loads(record.read_text()) != inputs:
        raise ValueError("different cache configuration")
    record.write_text(json.dumps(inputs))
    model, _ = restore()
    model.eval()
    for s in TRAIN[:limit]:
        for role in ROLES:
            _, sources = files(role, s)
            deadline = time.monotonic() + wait
            while not sources[0].exists() and time.monotonic() < deadline:
                time.sleep(4)
            cache(model, role, s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=int, default=0)
    parser.add_argument("--limit", type=int, default=len(TRAIN))
    cfg = parser.parse_args()
    prepare(cfg.wait, cfg.limit)
