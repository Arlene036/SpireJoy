"""Estimate the value of a fork relative to skipping under four frozen executors.

One row per root option and policy RNG. Keep unknown boss events out of the
denominator for conditional rates and report joint victory-and-payoff separately.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g9_use import evidence, linked
from g15_model import signal
from g21_collect import HOLD, OUT, ROLES, digest, read, write
from g21_data import receipt, validate

KEYS = ("base", "build", "combat", "joint")
FIELDS = ("win", "return", "win_with_play", "win_with_payoff", "win_with_new_payoff")


def estimates(array):
    """Contrasts are linear on probabilities, not ratios of success counts."""
    a, b, c, d = np.moveaxis(np.asarray(array, dtype=float), -1, 0)
    return {
        "build_only": b - a,
        "combat_only": c - a,
        "both": d - a,
        "interaction": d - b - c + a,
    }


def summarize(groups):
    ordered = sorted(groups)
    x = np.array([np.mean(groups[i], axis=0) for i in ordered])
    if len(x) == 0:
        return {"clusters": 0, "observations": 0}
    if x.shape[1:] != (len(FIELDS), 4):
        raise ValueError("incomplete factorial")
    # Equal weight per opening. Keep arms, menus and both draws of policy randomness together.
    rng = np.random.default_rng(21103)
    idx = rng.integers(0, len(x), size=(5000, len(x)))
    contrast = {}
    for k, d in estimates(x).items():
        ends = np.quantile(d[idx].mean(1), [0.025, 0.975], axis=0)
        contrast[k] = np.vstack([d.mean(0), ends]).T.tolist() if len(x) > 1 else None
    return {
        "clusters": len(x),
        "observations": sum(len(v) for v in groups.values()),
        "mean": x.mean(0).T.tolist(),
        "contrast": contrast,
    }


def outcome(row, offer, held, catalog):
    # Restrict follow-up evidence to genuinely additional names seen in later drafts.
    # The same opportunity list is used when the intervention is to skip.
    names = catalog["targets"]
    picked = {
        names[str(p[2][p[3]][1])]
        for p in row["picks"]
        if p[2][p[3]][0] == 17 and str(p[2][p[3]][1]) in names
    }
    next_links = linked(picked - set(held), offer, catalog["sources"])
    info = Counter(trials=1, new_partner=int(bool(next_links)), wins=int(row["won"]))
    if not row["won"]:
        return info
    if len(row["bosses"]) != 2:
        raise ValueError("missing winning fights")
    deck = {n for n, _ in row["deck"]}
    if offer not in deck:
        return info
    info["retained"] = 1
    edges = linked(deck, offer, catalog["sources"])
    paid = set()
    for b in row["bosses"].values():
        played, transfers, hits = evidence(b)
        info["played"] |= int(offer in played)
        info["transfer"] |= int(bool(edges & transfers))
        paid |= edges & hits
    info["paid"] = int(bool(paid))
    info["new_paid"] = int(bool(next_links & paid))
    return info


def strata(act, opts, held, raw, x, catalog):
    skip = [j for j, (kind, _) in enumerate(opts) if kind == 18]
    if len(skip) != 1:
        return []
    strength = signal(np.asarray(x))
    cards = []
    for j, (kind, vid) in enumerate(opts):
        if kind != 17:
            continue
        name = catalog["targets"].get(str(vid))
        if not name or name in held:
            continue
        early = act <= 2 and strength[j] > 0 and raw[j] < max(raw)
        cards.append((j, skip[0], name, early))
    return cards


def values(matrix, record):
    # Joint events necessarily require a win. This makes no claim about losses.
    w, _, reward = map(float, matrix)
    if (
        w != record["wins"]
        or record["new_paid"] > record["paid"]
        or record["paid"] > record["played"]
        or record["played"] > w
    ):
        raise ValueError("invalid attribution")
    return np.array([w, reward, record["played"], record["paid"], record["new_paid"]])


def hero(h, labels, catalog, seeds=HOLD):
    groups = {
        k: defaultdict(list) for k in ("all", "early", "early_skip", "early_margin")
    }
    stats = {k: {a: Counter() for a in KEYS} for k in ("all", "early", "early_skip")}
    counts = Counter()
    for s in seeds:
        tag = f"{h}-{s}"
        runs = {}
        for k in KEYS:
            f = OUT / k / (tag + ".gz")
            if digest(f) != labels[k][tag]["files"][0]:
                raise ValueError("changed suffix")
            g, *lines = read(f)
            if k == KEYS[0]:
                start = g
            elif start != g:
                raise ValueError("unmatched prefix")
            runs[k] = {
                (i, r, a): row for row in lines for i, _, r, a, _ in [row["fork"]] if r
            }
            if set(runs[k]) != set(runs[KEYS[0]]):
                raise ValueError("unmatched continuations")
        roots = set(labels["base"][tag]["roots"])
        if not roots or any(set(labels[k][tag]["roots"]) != roots for k in KEYS):
            raise ValueError("unmatched interventions")
        expected = {(str(i), r, a) for i, r, a in runs["base"]}
        if not expected or len(expected) != len(runs["base"]):
            raise ValueError("invalid intervention keys")
        covered = set()
        for p, (_, held, _, raw, x, _) in zip(start["picks"], start["kg"], strict=True):
            act, _, opts, _, i = p
            if str(i) not in roots:
                continue
            covered.update((str(i), r, j) for r in (1, 2) for j in range(len(opts)))
            counts.update(menus=1, actions=len(opts), streams=2 * len(opts))
            for a, skip, name, early in strata(act, opts, held, raw, x, catalog):
                for r in (1, 2):
                    trials = []
                    for j in [a, skip] if early else [a]:
                        v = []
                        for k in KEYS:
                            row = runs[k][i, r, j]
                            outcome_stats = outcome(row, name, held, catalog)
                            if j == a:
                                stats["all"][k].update(outcome_stats)
                            if early:
                                stats["early" if j == a else "early_skip"][k].update(
                                    outcome_stats
                                )
                            y = labels[k][tag]["roots"][str(i)][r - 1][j]
                            v.append(values(y, outcome_stats))
                        trials.append(np.stack(v, axis=1))
                    groups["all"][s].append(trials[0])
                    if early:
                        groups["early"][s].append(trials[0])
                        groups["early_skip"][s].append(trials[1])
                        groups["early_margin"][s].append(trials[0] - trials[1])
        if covered != expected or {i for i, _, _ in covered} != roots:
            raise ValueError("unaccounted branch")
    return {
        "coverage": counts,
        "stats": stats,
        "estimates": {k: summarize(v) for k, v in groups.items()},
    }


def main():
    for k in KEYS:
        validate(k)
    labels = {k: json.loads((OUT / k / "labels.json").read_text()) for k in KEYS}
    result = {h: hero(h, labels, graph()) for h in ROLES}
    write(
        Path("results/graph21-forks.json"),
        {
            "actors": KEYS,
            "metrics": FIELDS,
            "inputs": {k: digest(receipt(k)) for k in KEYS},
            "roles": result,
        },
    )
    for h, data in result.items():
        print(h, data["coverage"], data["estimates"]["early_margin"])


if __name__ == "__main__":
    main()
