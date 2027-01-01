"""Finite-action policy advantages for paired menu continuations, without prefix scores."""

import json
from collections import Counter, defaultdict

import numpy as np

from g127_bank import MARK, REPS, ROOT, locks
from v8_collect import digest

WEIGHTS = np.array([0.3, 0.4, 0.3])


def per_stream(y):
    x = np.asarray(y, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] != REPS or x.shape[2] != 8 or x.shape[1] < 2:
        raise ValueError("expected one complete legal menu in each stream")
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1.000001:
        raise ValueError("invalid outcome")
    return x[:, :, :6].reshape(REPS, x.shape[1], 2, 3) @ WEIGHTS


def centered(logits, values):
    z = np.array(logits, dtype=np.float64)
    if values.shape != (len(z), 2) or z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("wrong policy support")
    p = np.exp(z - z.max())
    p /= p.sum()
    a = values - p @ values
    if np.max(np.abs(p @ a)) > 1e-10:
        raise ValueError("nonzero advantage mean")
    return a, p


def records():
    mark = json.loads(MARK.read_text())
    if mark["source"] != locks():
        raise ValueError("changed simulator or protocol")
    for key, code in mark["records"].items():
        p = ROOT / (key + ".json")
        if digest(p) != code:
            raise ValueError("changed menu")
        for q in json.loads(p.read_text()):
            yield key, q


def assign(raw):
    grids = {}
    totals = defaultdict(Counter)
    second = defaultdict(lambda: np.zeros(2))
    for k, q in records():
        if (k, q["j"]) in grids:
            raise ValueError("duplicate entry")
        grids[k, q["j"]] = q
    for (h, s, d), branches in raw.items():
        c = totals[h]
        for i, rows in enumerate(branches):
            keep = []
            for tag, r in rows:
                if tag == "draft":
                    q = grids.pop((f"{h}-{s}-{d}-{i}", r["index"]))
                    if q["n"] != r["n_classes"]:
                        raise ValueError("mismatched grid")
                    c.update(all_menus=1, all_options=q["n"])
                    if q.get("cap"):
                        c.update(excluded=1)
                        continue
                    y = np.array(q["ys"])
                    value = per_stream(y).mean(0)
                    a, p = centered(r["logits"], value)
                    r["menu_adv"] = a
                    second[h] += p @ (a * a)
                    c.update(
                        menus=1,
                        options=q["n"],
                        wins=int(y[:, :, 6].sum()),
                        stages=int(y[:, :, 7].sum()),
                        **{"act" + str(q["act"]): 1},
                        same_progress=int(np.ptp(value[:, 0]) < 1e-9),
                        same_joint=int(np.ptp(value[:, 1]) < 1e-9),
                        different=int(
                            not np.array_equal(
                                np.isclose(value[:, 0], value[:, 0].max()),
                                np.isclose(value[:, 1], value[:, 1].max()),
                            )
                        ),
                        sum_residual=float(max(abs(p @ a))),
                    )
                keep.append((tag, r))
            branches[i] = keep
    if grids:
        raise ValueError("unmatched labels")
    scales = {}
    for h, c in totals.items():
        scales[h] = np.sqrt(second[h] / c["menus"])
        if (scales[h] < 1e-9).any():
            raise ValueError("no signal")
        c.update(scale_progress=float(scales[h][0]), scale_joint=float(scales[h][1]))
    for (h, _, _), branches in raw.items():
        for rows in branches:
            for tag, r in rows:
                if tag == "draft":
                    r["menu_adv"] /= scales[h]
    return dict(totals)
