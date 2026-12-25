"""One voluntary decision per tower per stochastic continuation, no greedy behavior cloning."""

import json
from collections import Counter, defaultdict
from itertools import chain

import numpy as np

from g8_data import targets, views
from g17_data import route, split_rows
from g21_batches import pack
from g21_collect import OUT as PREV
from g21_collect import ROLES, TRAIN, digest, read
from g22_data import SAMPLES, tails, validate
from g22_reward import ARMS, calibrate, scores
from v9_data import decode


def leave_out(a):
    x = np.asarray(a, dtype=float)
    if x.ndim != 2 or len(x) != 8 or not np.isfinite(x).all():
        raise ValueError("need all eight repeats")
    return x - (x.sum(0) - x) / 7


def reservoir(rows, seed):
    # The simulator's per-tower reservoir holds up to 4 uniformly selected decisions.
    # Keep one randomly selected multi-action entry per tower when available.
    rng = np.random.default_rng(seed)
    for combat in (False, True):
        options = [
            x for x in rows if x["n_classes"] > 1 and bool(x["is_combat"]) == combat
        ]
        if options:
            yield options[rng.integers(len(options))]


def free(rows, extra):
    for b, samples in rows:
        i, _, r, a, _ = b["fork"]
        if extra and r == 9:
            continue
        if not (3 <= r <= 8 if extra else 1 <= r <= 2):
            raise ValueError("not a sampled suffix")
        yield b, samples, i, r, a


def data(net, name, smoke=None):
    ref = calibrate()
    if smoke is None:
        validate()
        seeds = TRAIN
        ys = json.loads((SAMPLES / "train.json").read_text())
        locks = json.loads((SAMPLES / "inputs.json").read_text())
    else:
        seeds, ys, locks = smoke
    col = ARMS.index(name)
    labels = json.loads((PREV / "start/labels.json").read_text())
    menu, streams, pay = {}, {}, {}
    items = [[], []]
    count = Counter()
    second = defaultdict(list)

    for s in seeds:
        for h, hero in enumerate(ROLES):
            key = h, s
            tag = f"{hero}-{s}"
            label = labels[tag]
            src = PREV / "start" / (tag + ".gz")
            extra = SAMPLES / src.name
            for path, exts, lock in (
                (src, (".gz", ".bin", ".tail"), label["files"]),
                (extra, (".gz", ".tail"), locks[tag]),
            ):
                if [digest(path.with_suffix(ext)) for ext in exts] != lock:
                    raise ValueError("input changed")
            g, *original = read(src)
            repeated, *additional = read(extra)
            if g != repeated or set(label["roots"]) != set(ys[tag]):
                raise ValueError("unmatched prefix")
            pay[key] = scores(label["natural"], ref[hero])
            advantages = {}
            for i, y in ys[tag].items():
                if y[:2] != label["roots"][i]:
                    raise ValueError("misaligned initial streams")
                curve = scores(y, ref[hero])
                streams[key, int(i)] = curve
                advantages[int(i)] = leave_out(curve[:, :, col])
            rows, m = views(g, hero, s, src.with_suffix(".bin"), Counter())
            menu.update({(key, i): v for i, v in m.items()})

            def add(x, stage, v, h=h, key=key):
                k = route(x)
                count[stage, h, k] += 1
                items[stage].append(
                    {
                        "key": key,
                        "route": k,
                        "adv": float(v),
                        "raw": x,
                        "bias": np.zeros_like(x["logits"]),
                    }
                )
                if stage:
                    second[h, k].append(v)

            for k, cap in enumerate((None, 12, 24)):
                rng = np.random.default_rng([h, s, k, 121])
                n = len(rows[k])
                for j in rng.choice(n, min(n, cap or n), replace=False):
                    add(rows[k][j], 0, 0)
            first = split_rows(original, decode(src.with_suffix(".tail")))
            later = tails(additional, decode(extra.with_suffix(".tail")))
            visited = set()
            for b, samples, i, r, a in chain(free(first, False), free(later, True)):
                if (i, r, a) in visited:
                    raise ValueError("repeated suffix")
                visited.add((i, r, a))
                v = advantages[i][r - 1, a]
                choices = {
                    j: (q[1], opts, act)
                    for (act, _, opts, _, j), q in zip(b["picks"], b["kg"], strict=True)
                }
                for row in reservoir(samples, [22, h, s, i, r, a]):
                    x = dict(row)
                    j = x["index"]
                    if not b["start"] <= j < b["end"]:
                        raise ValueError("forced root leaked")
                    if r > 2:
                        x["index"] += original[-1]["end"]
                    if not route(x):
                        k = key, x["index"]
                        if k in menu:
                            raise ValueError("index collision")
                        menu[k] = choices[j]
                    add(x, 1, v)
            if len(visited) != sum(v.size for v in advantages.values()):
                raise ValueError("incomplete action support")

    rms = {k: float(np.mean(np.square(v)) ** 0.5) for k, v in second.items()}
    for stage, rows in enumerate(items):
        for it in rows:
            h, r = it["key"][0], it["route"]
            it["weight"] = 0.5 / count[stage, h, r]
            if stage:
                it["adv"] /= max(1e-6, rms[h, r])
    natural, suffix = [pack(net, group, menu) for group in items]
    targets(natural, pay, {key: y.mean(0) for key, y in streams.items()}, col)
    for b in [*natural, *suffix]:
        b["weight"] *= 0.5
    for r in range(3):
        for part in (natural, suffix):
            if (
                abs(
                    sum(float(b["weight"].sum()) for b in part if b["route"] == r) - 0.5
                )
                > 1e-5
            ):
                raise ValueError("unbalanced tower")
    stats = {
        hero: {
            name: [count[j, h, r] for r in range(3)]
            for j, name in enumerate(("natural", "suffix"))
        }
        for h, hero in enumerate(ROLES)
    }
    return natural, suffix, streams, stats
