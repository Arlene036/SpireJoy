"""Change deck or relic tokens separately on the same menus with graph removed."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g81_gate import predict
from g89_audit import PANEL_FILE, panel
from g95_context import pairs
from g97_context import effects, swap
from g98_audit import actor
from g98_audit import repaired as normalized
from g98_play import corrected, stamp
from v8_collect import digest

POLICIES = ("binary", "practice", "terminal", "fixed", "early", "full")
CASES = ("deck_swap", "relics", "both")


def copies(rows):
    from ppo.e2e.tokens import XF

    inputs = []
    nonzero = matched = mismatch = 0
    for m, r in rows:
        changed = normalized(r)
        opts = r["cls_tok"][:3]
        raw = r["cont"][opts, XF["K_DECK_COPIES"]]
        fixed = changed["cont"][opts, XF["K_DECK_COPIES"]]
        nonzero += int((raw > 0).sum())
        matched += int((fixed > 0).sum())
        mismatch += int((fixed != raw).sum())
        if np.any(raw != fixed):
            inputs.extend([(m, r), (m, changed)])
    out = {
        "menus": len(rows),
        "offers": len(rows) * 3,
        "existing": matched,
        "original_nonzero": nonzero,
        "mismatch": mismatch,
        "affected": len(inputs) // 2,
        "actors": {},
    }
    if inputs:
        for k in POLICIES:
            p = np.asarray(predict(actor(k), inputs)).reshape((-1, 2, 4))
            out["actors"][k] = {
                "top_flips": int((p[:, 0].argmax(1) != p[:, 1].argmax(1)).sum()),
                "tv": paired(abs(p[:, 1] - p[:, 0]).sum(1) / 2),
            }
    return out


def study(h):
    groups = list(pairs(panel(h)))
    data = []
    equal = 0
    for (a, x), (b, y) in groups:
        equal += int(
            np.array_equal(
                np.sort(x["cat"][x["sec"] == 8, 17]),
                np.sort(y["cat"][y["sec"] == 8, 17]),
            )
        )
        for m, u, v in [(a, x, y), (b, y, x)]:
            copy = swap(u, u, "both")
            if any(not np.allclose(u[k], copy[k]) for k in u if k != "edge"):
                raise ValueError(
                    (
                        "self swap failed",
                        m["opening"],
                        [
                            k
                            for k in u
                            if k != "edge" and not np.allclose(u[k], copy[k])
                        ],
                    )
                )
            data.append((m, copy))
            data.extend((m, swap(u, v, k)) for k in CASES)
    out = {
        "pairs": len(groups),
        "copy_probe": copies(panel(h)),
        "identical_relics": equal,
        "actors": {},
    }
    for k in POLICIES:
        n = actor(k)
        n.edges.zero_()
        live = [(m, normalized(r)) for m, r in data] if corrected(k) else data
        out["actors"][k] = effects(np.asarray(predict(n, live)))
        if corrected(k):
            held = []
            for i, (m, r) in enumerate(live):
                u = live[i - i % 4][1]
                y = dict(r, cont=r["cont"].copy())
                y["cont"][r["cls_tok"], 169] = u["cont"][u["cls_tok"], 169]
                held.append((m, y))
            out["actors"][k]["fixed_count"] = effects(np.asarray(predict(n, held)))
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        out = {
            "source": digest(Path(__file__)),
            "panel": digest(PANEL_FILE),
            "swap": digest(Path("g97_context.py")),
            "audit": digest(Path("g98_audit.py")),
            "actors": {k: stamp(k) for k in POLICIES},
            "heroes": {h: study(h) for h in HEROES},
        }
    Path("results/graph98-context.json").write_text(encode(out) + "\n")
