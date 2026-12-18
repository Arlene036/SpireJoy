"""Held continuation audit only. Neither Pulse nor these continuations feed training."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

import numpy as np

import tandem_data
from echo_hold import DIRECTORY
from joyrm.tandem import TandemRewardModel, components
from junction_data import write
from pulse_reward import Pulse
from rise_replay import jobs
from tandem_collect import ROOT
from tandem_hold import panel
from v9_collect import ROLES, read

VARIANTS = (
    "binary",
    "echo",
    "tandem",
    "no_growth",
    "net_floor",
    "stacked",
    "no_gap",
    "no_impact",
)


def variations(r):
    """Only change the score assigned to the exact same completed battle."""
    if not r["reward"]:
        return dict.fromkeys(VARIANTS, 0.0)
    p, c, u, s, d = (
        r[k] for k in ("realized", "combat", "conversion", "scaling", "off_axis")
    )
    raw = [max(0, g["net"]) for g in r["growth"]]
    net = mean(n / (10 + n) for n in raw)

    def f(u, s, d):
        return components(p, c, u, s, d)[0]

    base = f(u, 0, d)
    return dict(
        zip(
            VARIANTS,
            [
                1.0,
                r["echo_joy"],
                r["joy"],
                base,
                f(u, net, d),
                base + 0.15 * s * (1 - base),
                f(u, s, 0),
                f(0, s, d),
            ],
            strict=True,
        )
    )


def held():
    for split, path, n in jobs():
        if not n:
            continue
        for fork, g in read(DIRECTORY / split / path.name)[1:]:
            yield (path.stem, fork[0]), g
    for m in tandem_data.load():
        for g in read(tandem_data.CACHE / (m["key"] + "-test.gz")):
            yield (m["key"], m["idx"]), g


def describe(rows, variants=VARIANTS, primary="tandem"):
    """Block openings together, including distinct menus and characters at one seed."""
    totals = Counter()
    judged = defaultdict(list)
    for k, slots in rows.items():
        totals["menus"] += 1
        for i in range(0, len(slots), 4):
            group = slots[i : i + 4]
            wins = [r for r in group if r["win"]]
            totals.update(
                streams=1,
                wins=len(wins),
                high=sum(r["high"] for r in wins),
                two_wins=len(wins) >= 2,
                mixed=0 < sum(r["high"] for r in wins) < len(wins),
            )
            for a, b in combinations(wins, 2):
                totals["pairs"] += 1
                if a["high"] == b["high"]:
                    continue
                totals["discordant"] += 1
                good, other = (a, b) if a["high"] else (b, a)
                judged[k[0].split("-")[1]].append(
                    [0.5 + 0.5 * np.sign(good[v] - other[v]) for v in variants]
                )
    out = {"counts": totals, "informative_seeds": len(judged)}
    if not judged:
        return out
    sums = np.array([np.sum(x, axis=0) for x in judged.values()])
    nums = np.array([len(x) for x in judged.values()])
    rng = np.random.default_rng(365)
    take = rng.integers(0, len(nums), size=(5000, len(nums)))
    sample = sums[take].sum(axis=1) / nums[take].sum(axis=1)[:, None]
    est = sums.sum(axis=0) / nums.sum()

    def interval(v, x):
        return [float(v), *np.quantile(x, [0.025, 0.975]).tolist()]

    out["agreement"] = {
        k: interval(est[i], sample[:, i]) for i, k in enumerate(variants)
    }
    j = variants.index(primary)
    out["delta"] = {
        k: interval(est[j] - est[i], sample[:, j] - sample[:, i])
        for i, k in enumerate(variants)
    }
    return out


def main():
    reference = panel()
    judge = TandemRewardModel()
    proxy = {h: Pulse(h) for h in ROLES}
    rows = defaultdict(list)
    for k, g in held():
        r = judge.evaluate(g)
        if reference[k][len(rows[k])] != [
            int(g["won"]),
            r["reward"],
            r.get("echo_reward", 0),
        ]:
            raise ValueError("held result changed")
        q = proxy[k[0].split("-")[0]]
        rows[k].append(
            {
                "win": g["won"],
                "high": g["won"] and q.target(g) >= q.reference["cut"],
                **variations(r),
            }
        )
    if {k: len(x) for k, x in rows.items()} != {
        k: len(x) for k, x in reference.items()
    }:
        raise ValueError("incomplete held results")
    out = {
        h: describe({k: x for k, x in rows.items() if k[0].startswith(h + "-")})
        for h in ROLES
    }
    out["overall"] = describe(rows)
    write(ROOT / "alignment.json", out)
    print(out["overall"])


if __name__ == "__main__":
    main()
