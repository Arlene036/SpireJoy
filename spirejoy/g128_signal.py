"""Does a preference estimated with two matched streams predict a third?"""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import g128_data as data
from g26_eval import HEROES, encode
from g65_panel import paired
from g128_objective import component, draft_target, scales
from v8_collect import digest


def contrasts(s, tau):
    p = np.array(s["prob"], dtype=float)
    p /= p.sum()
    q, v = component(s["ys"])
    result = {}
    for i, key in enumerate(("progress", "joint")):
        x = q[:, :, i]
        held = (x.sum(0) - x) / 2
        target = np.array(
            [draft_target(np.tile(row, (3, 1)), p, tau[i]) for row in held]
        )
        if key == "joint":
            # Post-hoc probe, never used for fitting. Blend only the candidate
            # prior, keeping 20% of the original policy and the same temperature.
            prior = 0.9 * p + 0.1 / len(p)
            soft = np.array(
                [
                    draft_target(np.tile(row, (3, 1)), prior, tau[i])
                    + 0.2 * (p - prior)
                    for row in held
                ]
            )
            low = p < 0.01
            avg = x.mean(0)
            best = np.isclose(avg, avg.max(), rtol=0, atol=1e-8)
            rare_best = bool(best.sum() == 1 and low[best.argmax()])
            result.update(
                options=len(p),
                low=int(low.sum()),
                rare_best=int(rare_best),
                top_low=int(low[target.mean(0).argmax()]),
                recovered=int(rare_best and target.mean(0).argmax() == best.argmax()),
                soft_recovered=int(
                    rare_best and soft.mean(0).argmax() == best.argmax()
                ),
                soft_delta=float(((soft - target) * x).sum(1).mean()),
                target_flip=int(target.mean(0).argmax() != p.argmax()),
            )
        change = target - p
        if not np.allclose(target.mean(0), draft_target(x, p, tau[i])):
            raise ValueError("fold mismatch")
        for outcome, vals in (
            ("fitted", held),
            ("held", x),
            ("first", v[:, :, 0]),
            ("pass", np.array(s["ys"])[:, :, 7]),
        ):
            result[key + "/" + outcome] = float((change * vals).sum(1).mean())
        result[key + "/tv"] = float(abs(change).sum(1).mean() / 2)
        result[key + "/no_difference"] = int(np.ptp(x.mean(0)) < 1e-8)
    return result


def main():
    inputs = (
        "g128_signal.py",
        "g128_data.py",
        "g128_objective.py",
        "g127_return.py",
        "g65_panel.py",
        data.mark("train"),
        data.mark("hold"),
    )
    out = {"source": {str(p): digest(Path(p)) for p in inputs}}
    tau = {}
    for part in ("train", "hold"):
        rows = list(data.records(part))
        out[part] = {}
        for h in HEROES:
            coverage = defaultdict(Counter)
            valid = []
            for r in rows:
                if r["hero"] != h:
                    continue
                c = coverage[str(r["ordinal"])]
                c[r["status"]] += 1
                if r["status"] == "complete":
                    c["options"] += r["n"]
                    valid.append(r)
            if part == "train":
                tau[h] = scales([r["ys"] for r in valid])[0]
            stats = [contrasts(r, tau[h]) for r in valid]
            out[part][h] = {
                "n": len(stats),
                "coverage": coverage,
                "counts": {
                    key: sum(s[key] for s in stats)
                    for key in (
                        "options",
                        "low",
                        "rare_best",
                        "recovered",
                        "soft_recovered",
                        "top_low",
                        "target_flip",
                    )
                },
                "stats": {k: paired([s[k] for s in stats]) for k in stats[0]},
            }
    Path("results/graph128-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
