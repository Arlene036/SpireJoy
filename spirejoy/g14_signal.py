"""Audit the simulation signal across paired continuation streams. No training imports this."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g14_collect import (
    DATA,
    EXTRA,
    OUT,
    ROLES,
    TRAIN,
    digest,
    read,
    select,
    split,
    verify,
    write,
)
from kg_report import Joy16RewardModel, Pulse, mesh_observe, strip, thin


def audit(pay):
    """Axes are [two continuation streams, legal action, W/R/Pulse]."""
    if pay.shape[0] != 2 or pay.shape[2] != 3:
        raise ValueError("missing matched stream")
    c = Counter(roots=1, trials=pay.shape[1] * 2)
    for values, test in ((pay[0], pay[1]), (pay[1], pay[0])):
        w, r, h = values.T
        c.update(streams=1, wins=w.sum().item(), highlights=h.sum().item())
        for name, weight in (("uniform", np.zeros_like(w)), ("W", w), ("R", r)):
            held = test[weight == weight.max()].mean(axis=0)
            c.update(
                {
                    name + "_" + k: float(v)
                    for k, v in zip(("win", "reward", "high"), held, strict=True)
                }
            )
        if not (np.any(h) and np.any((w == 1) & (h == 0))):
            continue
        c["mixed"] += 1
        d = r[h > 0, None] - r[(w == 1) & (h == 0)]
        c["within_stream_pairs"] += d.size
        c["correct"] += int((d > 0).sum())
        c["tie"] += int((d == 0).sum())
        c["correct_by_menu"] += float(((d > 0) + 0.5 * (d == 0)).mean())
    return c


# Effective coefficients in J, before the cap and square.
COMPONENTS = {
    "output": 0.15,
    "engine": 0.125,
    "synergy": 0.125,
    "realization": 0.10,
    "conversion": 0.25,
    "reuse": 0.25,
    "bonus": 1.0,
}


def summarize(openings):
    # Keep all comparisons of an opening together. Matched menus have equal weight.
    blocks = np.stack(openings)
    if blocks[:, 0].sum() == 0:
        return {}
    rng = np.random.default_rng(10490)
    sampled = blocks[rng.integers(len(blocks), size=(5000, len(blocks)))].sum(1)
    valid = sampled[sampled[:, 0] > 0]
    draws = valid[:, 1:] / valid[:, :1]
    return {
        k: [
            float(blocks[:, i + 1].sum() / blocks[:, 0].sum()),
            *np.quantile(draws[:, i], [0.025, 0.975]).tolist(),
        ]
        for i, k in enumerate(["concordance", *COMPONENTS])
    }


def measure(roles, seeds, manifest=None):
    judge = Joy16RewardModel()
    report = {}
    for h in roles:
        pulse = Pulse(h)
        c = Counter()
        blocks = []

        def value(b, pulse=pulse):
            clean = {k: v for k, v in b.items() if k not in ("kg", "fork")}
            result = judge.evaluate(clean)
            w = int(b["won"])
            r = result["reward"]
            high = (
                w
                and pulse.target(thin(mesh_observe.strip(strip(clean))))
                >= pulse.reference["cut"]
            )
            q = result.get("rule16", {})
            return [
                w,
                r,
                int(high),
                *[weight * q[k] if w else 0 for k, weight in COMPONENTS.items()],
            ]

        for s in seeds:
            totals = np.zeros(2 + len(COMPONENTS))
            tag = f"{h}-{s}"
            f = DATA / (tag + ".gz")
            extra = EXTRA / f.name
            if manifest and manifest[tag] != [
                digest(i) for i in (f, f.with_suffix(".bin"), extra)
            ]:
                raise ValueError("mismatched files")
            g, *first = read(f)
            verify(g, first)
            roots = select(g, first[0]["fork"][0] if first else -1)
            rest = split(g, read(extra), roots)
            for group in [first, *rest.values()]:
                if group:
                    n = group[0]["fork"][-1]
                    values = np.asarray(list(map(value, group))).reshape(2, n, -1)
                    a = audit(values[:, :, :3])
                    c.update(a)
                    totals[:2] += a["mixed"], a["correct_by_menu"]
                    for stream in values:
                        lo = stream[(stream[:, 0] == 1) & (stream[:, 2] == 0), 3:]
                        hi = stream[stream[:, 2] == 1, 3:]
                        if len(lo) and len(hi):
                            totals[2:] += hi.mean(0) - lo.mean(0)
            blocks.append(totals)
        c["same_menu"] = summarize(blocks)
        report[h] = c
        print(h, dict(c), flush=True)
    return report


if __name__ == "__main__":
    results = measure(ROLES, TRAIN, json.loads((OUT / "inputs.json").read_text()))
    write(Path("results/graph14-signal.json"), results)
