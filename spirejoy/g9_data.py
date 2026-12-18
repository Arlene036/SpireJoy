"""Match all menus to the natural PPO batch. Credit suffixes only after intervention."""

import json
import time
from collections import Counter

import numpy as np

from g7_fit import attach, features
from g8_data import load as initial
from g8_data import mix, root, score, targets
from g9_collect import BASE, DATA, OUT, ROLES, TRAIN, digest, lock, planned, read, split
from g9_tail import CACHE, verify_record
from joyrm.joy16 import Joy16RewardModel
from kg_fit import ROUTES, batches
from prism_cache import draw, stream
from v9_data import decode

MASS = 0.5


def await_path(f, wait):
    if wait:
        for _ in range(5400):
            if f.exists():
                return
            time.sleep(1)
    if not f.exists():
        raise FileNotFoundError(f)


def expand(net, wait=False, seeds=TRAIN):
    plan = planned()
    if json.loads((OUT / "lock.json").read_text()) != lock(plan):
        raise ValueError("changed schedule")
    parts, pay, pairs, counts = initial(net, seeds=seeds)
    judge = Joy16RewardModel()
    hashes = {}
    for s in seeds:
        for h, role in enumerate(ROLES):
            key = f"{role}-{s}"
            f = DATA / (key + ".gz")
            await_path(f, wait)
            g = read(BASE / f.name)[0]
            groups = split(g, read(f), plan[key])
            hashes[key] = digest(f)
            for branches in groups.values():
                i, y = root(g, branches, judge, counts[role])
                if ((h, s), i) in pairs:
                    raise ValueError("duplicate menu")
                pairs[(h, s), i] = y
        print("checked", s, len(pairs), flush=True)
    return parts, pay, pairs, {"coverage": counts, "files": hashes}


def ticks_for(s, role, i, rep, n):
    # rep 0 resumes the actual policy RNG after the root. The first
    # extra root gets exactly the first independent suffix stream.
    seed = s ^ (0x9ABA60F if role == "Silent" else 0x1EDC344)
    if rep == 0:
        source = stream(seed)
        for _ in range(i + 1):
            next(source)
    elif rep == 1:
        source = stream(next(stream(seed ^ 0x41ED7AC5)))
    else:
        raise ValueError("rep")
    return [next(source) for _ in range(n)]


def paired_adv(rewards):
    y = np.asarray(rewards, dtype=np.float64)
    if y.ndim != 3 or y.shape[0] != 2 or y.shape[-1] != 2:
        raise ValueError("expected two streams x legal actions x (win, reward)")
    return y - y[::-1]


def rows_for(h, s, judge, counts):
    role = ROLES[h]
    key = f"{role}-{s}"
    f = CACHE / (key + ".bin")
    records = verify_record(key)
    labels = [score(g, judge) for g in records]
    n = records[0]["fork"][-1]
    advantage = paired_adv(np.array(labels).reshape(2, n, 2))
    counts.update(
        roots=1,
        options=n,
        episodes=len(labels),
        binary_changes=int(np.count_nonzero(advantage[0, :, 0])),
        utility_changes=int(np.count_nonzero(advantage[0, :, 1])),
    )
    items = []
    by_idx = {}
    for r in decode(f):
        idx = r["index"]
        if idx in by_idx:
            raise ValueError("duplicate index")
        by_idx[idx] = r
    for g in records:
        i, _, rep, a, _ = g["fork"]
        lo, hi = g["start"], g["end"]
        ticks = ticks_for(s, role, i, rep, hi - lo)
        drafts = {}
        for p, q in zip(g["picks"], g["kg"], strict=True):
            act, _, options, c, j = p
            ix, held, _, _, x, z = q
            if ix != j or not np.allclose(
                x, features(held, options, act), atol=1e-6, rtol=0
            ):
                raise ValueError("history mismatch")
            drafts[j] = ((held, options, act), mix(z), c)
        pack = [[], [], []]
        for j in range(lo, hi):
            r = by_idx.pop(j, None)
            if r is None:
                continue
            if r["a"] != draw(r["logits"], ticks[j - lo]):
                raise ValueError(("action mismatch", key, rep, a, j))
            counts.update(verified_rows=1)
            k = 2 if r["is_combat"] else int(r["dtype"] != 10)
            menu = None
            if k == 0:
                menu, z, c = drafts.pop(j)
                if (
                    c != r["a"]
                    or not np.allclose(z, r["logits"], atol=1e-5, rtol=0)
                    or not np.array_equal(r["cls_kind"], np.array(menu[1])[:, 0])
                ):
                    raise ValueError("draft alignment")
            if r["n_classes"] > 1:
                pack[k].append((r, menu))
        if drafts:
            raise ValueError("missing draft")
        for k, seq in enumerate(pack):
            take = min(4, len(seq))
            rng = np.random.default_rng([h, s, rep, a, k, 981])
            for j in rng.choice(len(seq), take, replace=False):
                r, menu = seq[j]
                counts[ROUTES[k]] += 1
                items.append(
                    {
                        "raw": r,
                        "menu": menu,
                        "bias": np.zeros_like(r["logits"]),
                        "route": k,
                        "adv": 0.0,
                        "signal": advantage[rep, a],
                        "role": h,
                        "weight": 1 / (2 * n * take),
                    }
                )
    if by_idx:
        raise ValueError("data before intervention")
    return items, digest(f)


def continuation(net, wait=False, seeds=TRAIN):
    counts = {r: Counter() for r in ROLES}
    judge = Joy16RewardModel()
    hashes = {}
    items = []
    for s in seeds:
        for h, r in enumerate(ROLES):
            for directory, ext in [(DATA, "gz"), (CACHE, "bin")]:
                await_path(directory / f"{r}-{s}.{ext}", wait)
            rows, hashes[f"{r}-{s}"] = rows_for(h, s, judge, counts[r])
            items.extend(rows)
        print("reconciled", s, len(items), flush=True)
    # Equal mass per tower and role. Give each observed trajectory the same
    # weight within a menu even if one continuation lasted much longer.
    for h in range(2):
        for k in range(3):
            seq = [r for r in items if r["role"] == h and r["route"] == k]
            weights = np.array([r["weight"] for r in seq])
            weights /= weights.sum()
            sig = np.stack([r["signal"] for r in seq])
            rms = np.sqrt(weights @ (sig**2))
            for r, v, wt in zip(seq, sig, weights, strict=True):
                r["signal"] = v / np.maximum(1e-6, rms)
                r["weight"] = 0.5 * float(wt)
    parts = batches(net, items)
    ordered = sorted(items, key=lambda r: (r["route"], r["raw"]["n_tok"]))
    offset = 0
    for j, b in enumerate(parts):
        import torch

        seq = ordered[offset : offset + len(b["action"])]
        offset += len(seq)
        if any(
            r["route"] != b["route"] or r["raw"]["a"] != a
            for r, a in zip(seq, b["action"].tolist(), strict=True)
        ):
            raise ValueError("misordered suffixes")
        b["signal"] = torch.tensor(
            np.stack([r["signal"] for r in seq]), dtype=torch.float32
        )
        b["pref"] = None
        if b["route"] == 0:
            b["ids"] = list(range(len(seq)))
            parts[j] = attach(b, [r["menu"] for r in seq])
    if offset != len(ordered):
        raise ValueError("missing suffix rows")
    return parts, {"coverage": counts, "files": hashes}


def training_data(natural, extra, col):
    parts, pay, pairs, _ = natural
    result = [{**b, "adv": b["adv"].clone()} for b in parts]
    targets(result, pay, pairs, col)
    if extra is not None:
        for b in result:
            b["weight"] = b["weight"] * (1 - MASS)
        result.extend(
            {**b, "adv": b["signal"][:, col], "weight": b["weight"] * MASS}
            for b in extra[0]
        )
    return result
