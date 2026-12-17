"""Only natural on-policy decisions carry terminal returns. Forks teach prediction."""

from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np

from delta_data import quality
from duet_reward import Duet
from stride_collect import ROOT, TRAIN
from stride_events import N_TARGETS, windows
from v9_collect import ROLES, digest, read
from v9_data import decode

FIT = TRAIN[:48]
HOLD = TRAIN[48:]
BUDGET = 16


def validate_natural(game, rows, states):
    if (
        game["start"] != 0
        or game["end"] != len(states)
        or sum(game["counts"]) != len(states)
    ):
        raise ValueError("incomplete trajectory")
    if not all(
        0 <= i < len(states) and states["tower"][i] == row["is_combat"]
        for i, row in rows.items()
    ):
        raise ValueError("incorrect tower")
    menus = {}
    for a, _, opts, c, i in game["picks"]:
        row = rows[i]
        if not (
            1 <= a <= 3
            and row["dtype"] == 10
            and not row["is_combat"]
            and row["a"] == c
            and len(opts) == row["n_classes"]
            and list(row["cls_kind"]) == [o[0] for o in opts]
            and i not in menus
        ):
            raise ValueError("rewritten menu")
        menus[i] = a
    return menus


def short_menus(menus, rows, children):
    by_act = {}
    for g in children:
        i, act, _, _, n = g["fork"]
        if (
            set(g) != {"fork", "suffix", "end"}
            or len(g["suffix"]) > 3
            or menus.get(i) != act
            or by_act.setdefault(act, i) != i
            or rows[i]["n_classes"] != n
        ):
            raise ValueError("not a scheduled short fork")
    if set(by_act) != set(menus.values()):
        raise ValueError("missing act")
    yield from windows(children, 2)


def dataset(starts):
    if starts not in (FIT, HOLD):
        raise ValueError("fixed opening split only")
    rules = {k: Duet(k) for k in ROLES}
    pool = defaultdict(list)
    panels = []
    fingerprint = sha256()
    hist = Counter()
    stats = {k: Counter() for k in ROLES}
    for s in starts:
        for k in ROLES:
            counts = stats[k]
            path = ROOT / "train" / f"{k}-{s}.gz"
            for src in (path, path.with_suffix(".bin"), path.with_suffix(".bin.h")):
                fingerprint.update(bytes.fromhex(digest(src)))
            main, *children = read(path)
            data = list(decode(path.with_suffix(".bin")))
            rows = {r["index"]: r for r in data}
            if len(data) != len(rows):
                raise ValueError("duplicate decision")
            states = np.memmap(
                path.with_suffix(".bin.h"),
                dtype=[("tower", "<u4"), ("h", "<f4", 256)],
                mode="r",
            )
            menus = validate_natural(main, rows, states)
            counts.update(
                runs=1, decisions=len(states), won=int(main["won"]), forks=len(children)
            )
            for i, board in short_menus(menus, rows, children):
                counts.update(roots=1, options=rows[i]["n_classes"])
                if board is None or rows[i]["n_classes"] == 1:
                    counts["excluded"] += 1
                    continue
                counts[f"horizon_{board.shape[2]}"] += 1
                y = board.mean(axis=(0, 2))[:, :N_TARGETS]
                panels.append((s, k, menus[i], rows[i], y - y.mean(0)))
            if starts == HOLD:
                continue
            base = rules[k].base.target(main)
            q = quality([main["won"], base, rules[k].target(main)])
            y = np.array([main["won"], base, q], float)
            for t in (False, True):
                eligible = [r for r in data if r["sample"] and r["is_combat"] == t]
                rng = np.random.default_rng([s, ROLES.index(k), int(t), 305])
                idx = rng.choice(
                    len(eligible), min(len(eligible), BUDGET), replace=False
                )
                for j in idx:
                    r = eligible[j]
                    pool[k, t, False].append(
                        dict(r, h=states["h"][r["index"]].copy(), outcome=y)
                    )
                    hist[("combat" if t else "build") + "_" + k] += 1
    return (
        pool,
        panels,
        {
            "counts": stats,
            "sample": hist,
            "inputs": fingerprint.hexdigest(),
            "menus": len(panels),
        },
    )
