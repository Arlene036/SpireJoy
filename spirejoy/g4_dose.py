"""Independent local ablations. No rollout outcomes or parameter selection."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g4_collect import ROOT
from g4_eval import LABELS
from kg_panel import fixed
from kg_run import ROLES, write

OUT = Path("results/graph4-dose.json")


def ranked(z, k, t):
    # Greedy serving is rank-only. Each frozen network retains its own skip.
    a = z.copy()
    a[:, :3] += k[:, :3] * t
    a[:, :3] += (z[:, :3].max(1) - a[:, :3].max(1))[:, None]
    action = a.argmax(1)
    if np.any((action == 3) != (z.argmax(1) == 3)):
        raise ValueError("skip flip")
    return action


def audit():
    v = load_vocab()
    stats = json.loads(Path("results/graph3.json").read_text())["community"]
    rows = list(fixed())
    panels = {}
    for h in ROLES:
        ix = [i for i, u in enumerate(rows) if u[0] == h]
        k = np.stack([rows[i][-1] for i in ix]).astype(float)
        opts = [
            [v[a][1].removesuffix("_CARD") for _, a in rows[i][3]["opts"][:3]]
            for i in ix
        ]
        u = k[:, :3]
        eligible = np.ptp(u, axis=1) > 0
        hit = u.max(1) > 0
        panel = panels[h] = {
            "menus": len(ix),
            "covered": int(hit.sum()),
            "informative": int(eligible.sum()),
            "nonzero_slots": int((u > 0).sum()),
            "arms": {},
        }
        for label in LABELS:
            z = np.load(ROOT / f"{label}.npy")[ix].astype(float)
            base = z.argmax(1)
            valid = eligible & (base != 3)
            rem = np.flatnonzero(valid)
            free = rem[u[rem, base[rem]] < u[rem].max(1)]
            m = panel["arms"][label] = {
                "non_skip_informative": int(valid.sum()),
                "room": len(free),
                "doses": {},
            }
            for scale in (0, 1, 3, 6):
                a = ranked(z, k, scale)
                diff = a != base
                shuffled = np.random.default_rng(881).permuted(u, axis=1)
                placebo = ranked(z, shuffled, scale)
                movement = u[rem, a[rem]] - u[rem, base[rem]]
                if np.any(movement < 0):
                    raise ValueError("invalid graph direction")
                by_card = {card: Counter() for card in stats[h]}
                for i, names in enumerate(opts):
                    for j, name in enumerate(names):
                        if name not in by_card:
                            continue
                        by_card[name].update(
                            offers=1,
                            positive=int(u[i, j] > 0),
                            top=int(u[i, j] == max(u[i]) > 0),
                            selected=int(a[i] == j),
                            skip=int(a[i] == 3),
                        )
                m["doses"][scale] = {
                    "flips": int(diff.sum()),
                    "shuffled_flips": int((placebo != base).sum()),
                    "aligned": int((u[rem, a[rem]] == u[rem].max(1)).sum()),
                    "cards": by_card,
                }
    write(OUT, panels)
    for label in ("edgelink", "edgecontext"):
        print(
            label,
            [
                (
                    h,
                    r["covered"],
                    r["informative"],
                    r["arms"][label]["room"],
                    [p["flips"] for p in r["arms"][label]["doses"].values()],
                )
                for h, r in panels.items()
            ],
        )


if __name__ == "__main__":
    audit()
