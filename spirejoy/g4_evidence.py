"""Test the authored prior against every simulated branch before any parameter update."""

from pathlib import Path

import numpy as np

from g4_collect import DIR, REPS, choose, verified
from joyrm.joy16 import Joy16RewardModel
from kg_run import ROLES, TRAIN, check, inspect, read, write

OUT = Path("results/graph4-forks.json")


def contrast(k, eligible, y):
    # Average within menu before averaging across menus. Never compare to skip.
    high, low = np.where(
        (k[:, None] > k[None, :] + 1e-6) & eligible[:, None] & eligible[None, :]
    )
    if not len(high):
        return None
    d = y[high] - y[low]
    return d.mean(0)


def menu(src, judge, h, s):
    name = f"{h}-{s}.gz"
    (g,) = read(src / name)
    root = choose(h, s, g)
    k, z, _ = inspect(g, 0, True)[root[-1]]
    eligible = np.array([v == 17 for v, _ in root[2]])
    actual = verified(g, root, read(DIR / name))
    ys = []
    for a in actual:
        a.pop("kg", None)
        a.pop("fork")
        r = judge.evaluate(a)
        ys.append([float(a["won"]), r["reward"], r["rule16"]["P"] if a["won"] else 0.0])
    y = np.asarray(ys).reshape(REPS, len(k), 3).mean(0)
    base = int(np.argmax(z))
    result = {}
    for scale in (0, 1, 3, 6):
        # Keep the original greedy skip. z is the original temperature-scaled score.
        j = int(np.argmax(z * 1.5 + scale * k)) if eligible[base] else base
        result[scale] = np.r_[float(j != base), y[j]]
    return result, contrast(k, eligible, y)


def summarize(rows):
    d = np.asarray([r for _, r in rows if r is not None])
    rng = np.random.default_rng(14161)
    q = d[rng.integers(len(d), size=(10000, len(d)))].mean(1)
    out = {
        "menus": len(rows),
        "strict": len(d),
        "higher_minus_lower": np.column_stack(
            [d.mean(0), *np.quantile(q, [0.025, 0.975], axis=0)]
        ).tolist(),
        "doses": {},
    }
    for t in (0, 1, 3, 6):
        a = np.asarray([x[t] for x, _ in rows])
        delta = a[:, 1:] - np.asarray([x[0][1:] for x, _ in rows])
        out["doses"][t] = {
            "changes": int(a[:, 0].sum()),
            "mean": a[:, 1:].mean(0).tolist(),
            "delta": delta.mean(0).tolist(),
        }
    return out


def run():
    src = check("parent", 0, True)
    judge = Joy16RewardModel()
    out = {}
    for h in ROLES:
        r = summarize([menu(src, judge, h, s) for s in TRAIN])
        out[h] = r
        print(h, r["strict"], r["higher_minus_lower"], r["doses"][6], flush=True)
    write(OUT, out)


if __name__ == "__main__":
    run()
