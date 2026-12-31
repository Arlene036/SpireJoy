"""Outcome-selected training histories only. Locate where the terminal signal appears."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g100_bank as bank
from g26_eval import encode
from g81_bank import BANK
from g81_reach import OUT, read
from g102_play import BASE, TEST, settings, stamp
from v8_collect import digest


def jobs():
    for r in read():
        p = r["best"]
        actions = p["actions"]
        gates = p["gates"]
        boss = 0
        if r["opening"] in TEST:
            raise ValueError("split violation")
        for i, (start, a, _, fight, kind) in enumerate(gates):
            if a != 3 or fight is None or kind != "boss":
                continue
            boss += 1
            end = gates[i + 1][0] if i + 1 < len(gates) else len(actions)
            ids = [
                j
                for j in range(start, end)
                if actions[j][0] in (1, 2) and actions[j][2] > 1
            ]
            seen = set()
            for t, q in enumerate(
                (0, len(ids) // 2, max(0, len(ids) - 6), len(ids) - 1)
            ):
                if q < 0 or q in seen or not ids:
                    continue
                seen.add(q)
                yield (
                    boss,
                    t,
                    int(p["won"]),
                    [
                        "frontier",
                        r["hero"],
                        r["opening"],
                        a,
                        1,
                        actions[: ids[q]],
                    ],
                )


def summarize(y):
    if y.ndim != 3 or y.shape[0] != 4 or y.shape[1] < 2 or y.shape[-1] != 7:
        raise ValueError("partial sweep")
    if not y[:, :, 6].all():
        return Counter(menus=1, invalid=1)
    w, j, b = y[:, :, :3].mean(0).T
    shared = np.any((j >= j.max() - 1e-7) & (j + w >= (j + w).max() - 1e-7))
    return Counter(
        menus=1,
        valid=1,
        attempts=4 * len(w),
        wins=int(y[:, :, 0].sum()),
        fights=int(y[:, :, 2].sum()),
        fight_split=int(np.ptp(b) > 0),
        won_split=int(np.ptp(w) > 0),
        flip=int(not shared),
    )


def one(job):
    boss, t, solved, task = job
    actual = task
    key = (task[2], len(task[-1]))
    checksum = bank.collect(actual)
    p = bank.path(actual)
    if digest(p) != checksum:
        raise ValueError("partial result")
    with np.load(p, allow_pickle=False) as z:
        summary = summarize(z["returns"])
    return (task[1], boss, t, solved, key, summary)


def path(task):
    return bank.FOLDER / f"{task[2]}_{len(task[5])}.npz"


def main(n):
    folder = BASE / "frontier"
    folder.mkdir(exist_ok=True)
    tasks = list(jobs())
    if len({path(x[-1]) for x in tasks}) != len(tasks):
        raise ValueError("duplicate prefix")
    with (
        patch.multiple(bank, FOLDER=folder, settings=settings, path=path, REPS=4),
        ThreadPoolExecutor(n) as pool,
    ):
        data = list(pool.map(one, tasks))
    counts = {}
    for h, boss, t, solved, key, c in data:
        for name in (f"{h}/{boss}/{t}", f"both/{boss}/{t}", f"original_win/{solved}"):
            counts.setdefault(name, Counter()).update(c)
    r = {
        "source": digest(Path(__file__)),
        "reader": digest(Path("g100_bank.py")),
        "actor": stamp("cold"),
        "archives": [digest(p) for p in (BANK, OUT)],
        "paths": {
            f"{h}/{b}": len(
                {
                    key[0]
                    for hero, stage, _, _, key, _ in data
                    if h == hero and b == stage
                }
            )
            for h in ("Ironclad", "Silent")
            for b in (1, 2)
        },
        "stats": counts,
    }
    Path("results/graph102-frontier.json").write_text(encode(r) + "\n")
    print(len(data), r["paths"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
