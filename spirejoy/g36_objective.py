"""Terminal and local paired advantages plus an optional all-choice objective."""

from collections import Counter

import numpy as np


def prepare(episodes, arm):
    natural, panels, targets = [], [], []
    audit = Counter()
    for g, rows, _, _ in episodes:
        sampled = []
        for r in rows:
            if "tactics" in r:
                for v in r["tactics"]:
                    v["value"] = float(v["clear"])
                panels.append(r)
            if not (r["sample"] or "edge" in r):
                continue
            if "trials" in r:
                trials = r["trials"]
                n = r["n_classes"]
                if (
                    len(trials) != 3
                    or any(len(t) != n for t in trials)
                    or "edge" not in r
                ):
                    raise ValueError("incomplete menu")
                audit.update(menus=1, options=n, draws=3 * n)
                for t in trials:
                    audit.update(
                        wins=sum(a["won"] for a in t),
                        act1=sum(a["acts"] > 0 for a in t),
                    )
                branches = [
                    {
                        key: sum(a[key] for a in col) / 3
                        for key in ("joy", "won", "acts", "cleared")
                    }
                    for col in zip(*trials, strict=True)
                ]
                q = np.array([0.5 * (a["joy"] + a["won"]) for a in branches])
                if np.ptp(q) > 1e-8:
                    audit["variable"] += 1
                    if arm == "list":
                        targets.append((r, q))
                if arm not in ("repeat", "list"):
                    branches = trials[1]
                audit["used_draws"] += (3 if arm in ("repeat", "list") else 1) * n
                r = dict(r, branches=branches)
            sampled.append(r)
        natural.append((g, sampled))
    return natural, panels, targets, dict(audit)


def observe(rows):
    c = Counter()
    for _, rs in rows:
        for r in rs:
            if "edge" not in r:
                continue
            z = np.asarray(r["logits"], dtype=float)
            p = np.exp(z - z.max())
            p /= p.sum()
            skip = np.asarray(r["cls_kind"]) == 18
            if len(p) != len(skip):
                raise ValueError("action count")
            c.update(
                menus=1,
                skip=int(skip[r["a"]]),
                p_skip=p[skip].sum(),
                top=p.max(),
                bits=-np.sum(p * np.log2(p.clip(min=1e-20))),
            )
    return dict(c)
