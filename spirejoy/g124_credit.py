"""Paired initial policy derivative in the sampled logits, before clipping and Adam."""

from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g117_objective import decode_trial
from g122_train import rewards
from g123_credit import split, summarize, within_outcome
from g124_collect import gather
from g124_train import late_adv
from v8_collect import digest

OUT = Path("results/graph124-credit.json")


def geometry(u, v):
    a, b = map(np.asarray, (u, v))
    w = a[:, 0]
    x, y = (m[:, 2:-2].sum(1) * np.sqrt(w) for m in (a, b))
    den = np.linalg.norm(x)
    return {
        "cos": float(x @ y / (den * np.linalg.norm(y))),
        "shift": float(np.linalg.norm(x - y) / den),
        "flips": int((x * y < 0).sum()),
    }


def report():
    store = {h: ([], []) for h in HEROES}
    for t, group in gather():
        a = split(group)
        b = a.copy()
        k, l = (np.array([x[q] for x in group]) for q in ("K", "L"))
        b[:, 1] = 0.15 * (k - k.mean()) * len(k) / (len(k) - 1)
        b[:, 2] = 0.10 * (l - l.mean()) * len(l) / (len(l) - 1)
        for z, r in ((a, rewards(group)), (b, late_adv(group))):
            if not np.allclose(z.sum(1), r, atol=1e-10, rtol=0):
                raise ValueError("failed to reconstruct objective")
        ds = [within_outcome(z, group) for z in (a, b)]
        for i, x in enumerate(group):
            for r, _ in decode_trial(x):
                z = r["logits"].astype(float)
                p = np.exp(z - z.max())
                p /= p.sum()
                sharp = int(p.max() >= 0.995)
                p[r["a"]] -= 1
                for data, m, d in zip(store[t["hero"]], (a, b), ds, strict=True):
                    data.append([p @ p, sharp, *m[i], d[i], x["clear"]])
    doc = {"source": digest(Path(__file__))}
    for h, (u, v) in store.items():
        stats = summarize(v)
        direction = stats["direction"]
        direction["last4"] = direction.pop("mean")
        doc[h] = {"standard": summarize(u), "late": stats, **geometry(u, v)}
    return doc


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
