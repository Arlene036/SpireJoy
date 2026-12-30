"""Change deck or relic tokens separately on the same menus with graph removed."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g81_gate import predict
from g89_audit import PANEL_FILE, panel
from g95_context import pairs
from g97_audit import actor
from g97_play import stamp
from v8_collect import digest

POLICIES = ("binary", "practice", "more", "full")
CASES = ("deck_swap", "relics", "both")


def swap(x, y, kind):
    from ppo.e2e.tokens import XF

    if kind not in CASES or tuple(x["cls_kind"]) != (17, 17, 17, 18):
        raise ValueError("unexpected context")
    deck = y if kind in ("deck_swap", "both") else x
    relic = y if kind in ("relics", "both") else x
    data = dict(x, edge=np.zeros_like(x["edge"]))
    entries = []
    for i, s in enumerate(x["sec"]):
        if s in (29, 8):
            continue
        donor = {27: deck, 28: relic}.get(s)
        if donor is None:
            entries.append((x, i))
        else:
            (j,) = np.where(donor["sec"] == s)[0]
            entries.append((donor, j))
    # Restore the canonical order: header, deck, relics, potions and actions.
    pos = next(i for i, (d, j) in enumerate(entries) if d["sec"][j] in (9, 32))
    cards = [
        (d, i) for d, s in ((deck, 29), (relic, 8)) for i in np.where(d["sec"] == s)[0]
    ]
    entries[pos:pos] = cards
    for k in ("sec", "cat", "cont", "tok_flags"):
        data[k] = np.stack([d[k][i] for d, i in entries])
    data["n_tok"] = len(entries)
    data["cls_tok"] = np.array(
        [i for i, (d, j) in enumerate(entries) if d is x and j in x["cls_tok"]],
        dtype=x["cls_tok"].dtype,
    )
    if data["cls_tok"].shape != (4,) or not np.array_equal(
        data["cat"][data["cls_tok"]], x["cat"][x["cls_tok"]]
    ):
        raise ValueError("changed options")
    for k in ("R_DECK", "R_DECK_UPG", "R_RELICS"):
        d = relic if k == "R_RELICS" else deck
        data["cont"][0, XF[k]] = d["cont"][0, XF[k]]
    parts = []
    for i, (d, j) in enumerate(entries):
        ids = np.flatnonzero(d["pool_tok"] == j)
        if len(ids):
            parts.append(
                (
                    np.full_like(d["pool_tok"][ids], i),
                    d["pool_vid"][ids],
                    d["pool_w"][ids],
                )
            )
    for k, v in zip(
        ("pool_tok", "pool_vid", "pool_w"), zip(*parts, strict=True), strict=True
    ):
        data[k] = np.concatenate(v)
    data["n_pool"] = len(data["pool_tok"])
    # Preserve the actual sampler's option fields. Test a repaired counter separately.
    return data


def normalized(row):
    from ppo.e2e.tokens import XF

    out = dict(row, cont=row["cont"].copy())
    count = {
        v: w
        for v, w, t in zip(out["pool_vid"], out["pool_w"], out["pool_tok"], strict=True)
        if out["sec"][t] == 27
    }
    for i in out["cls_tok"][:3]:
        out["cont"][i, XF["K_DECK_COPIES"]] = count.get(out["cat"][i, 17], 0) / 5
    return out


def effects(p):
    z = p.reshape((-1, 2, 4, 4))
    q = z[:, :, :, :3] / z[:, :, :, :3].sum(-1, keepdims=True)
    out = {}
    for i, k in enumerate(CASES, 1):
        out[k] = {
            "flip": paired((q[:, :, 0].argmax(-1) != q[:, :, i].argmax(-1)).mean(1)),
            "tv": paired(np.abs(q[:, :, 0] - q[:, :, i]).sum(-1).mean(1) / 2),
            "skip": paired(np.abs(z[:, :, 0, 3] - z[:, :, i, 3]).mean(1)),
        }
    out["joint_nonadditivity"] = paired(
        np.abs(q[:, :, 0] - q[:, :, 1] - q[:, :, 2] + q[:, :, 3]).sum(-1).mean(1) / 2
    )
    return out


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
        out["actors"][k] = effects(np.asarray(predict(n, data)))
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        out = {
            "source": digest(Path(__file__)),
            "panel": digest(PANEL_FILE),
            "actors": {k: stamp(k) for k in POLICIES},
            "heroes": {h: study(h) for h in HEROES},
        }
    Path("results/graph97-context.json").write_text(encode(out) + "\n")
