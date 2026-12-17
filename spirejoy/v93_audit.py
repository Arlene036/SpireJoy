"""From coverage to learning signals. Never called by the sampling or training code."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from v9_collect import ROLES, ROOT, read
from v9_score import fights, score
from v91_collect import offered, verify
from v92_rank import stable_pairs
from v93_context import OUT
from v93_run import ARMS, BLOCK
from v93_schedule import contexts


def relation(opts, pairs, key):
    """Count a direction once even if the offer contains multiple copies."""
    ix = {i for i, x in enumerate(opts) if x[0] == 17 and x[1] == key}
    skip = {i for i, x in enumerate(opts) if x[0] == 18}
    wins = any(i in ix and j not in ix for i, j in pairs)
    losses = any(i not in ix and j in ix for i, j in pairs)
    vs_skip = {
        1 if i in ix else -1
        for i, j in pairs
        if (i in ix and j in skip) or (j in ix and i in skip)
    }
    return wins, losses, next(iter(vs_skip)) if len(vs_skip) == 1 else 0


def contrasts(cases):
    out = Counter(contrasts=0, both_ranked=0, both_vs_skip=0, opposite_vs_skip=0)
    for group in cases.values():
        tests = set()
        for (x, a), (y, b) in combinations(group, 2):
            if sum(abs(i - j) for i, j in zip(x, y, strict=True)) < 2:
                continue
            tests.add("contrasts")
            if any(a[:2]) and any(b[:2]):
                tests.add("both_ranked")
            if a[2] and b[2]:
                tests.add("both_vs_skip")
                if a[2] != b[2]:
                    tests.add("opposite_vs_skip")
        out.update(tests)
    return out


def audit(arm, tasks, public):
    folder = OUT / arm / "train"
    config = json.loads((folder / "config.json").read_text())
    menus = {(r, s): indices for r, s, indices in config[-1]}
    cal = json.loads((ROOT / "calibration.json").read_text())
    vocab = load_vocab()
    coverage = json.loads((OUT / "coverage.json").read_text())[0]
    result = {}
    for role in ROLES:
        cases = defaultdict(list)
        counts = defaultdict(Counter)
        n = 0
        for r, s, p in tasks:
            if r != role:
                continue
            path = folder / p.name
            record = read(p)[0]
            verify([(r, s, path)], {(r, s): record}, menus)
            branches = read(path)[1:]
            for act, _, opts, _, idx in record["picks"]:
                for k in offered(opts):
                    counts[k]["seen"] += 1
                if idx not in menus[r, s]:
                    continue
                grid = np.full((4, len(opts), 2), np.nan)
                for g in branches:
                    ref, _, rep, pos, _ = g["fork"]
                    if idx == ref:
                        w = float(g["won"])
                        grid[rep, pos] = w, w * score(fights(g), cal, r)["S"]
                ranked = stable_pairs(grid, 0.8)
                n += len(ranked)
                for k in offered(opts):
                    a = relation(opts, ranked, k)
                    cases[act, k].append((public[r, s][idx], a))
                    counts[k].update(
                        branched=1,
                        positive=int(a[0]),
                        negative=int(a[1]),
                        beats_skip=int(a[2] > 0),
                        below_skip=int(a[2] < 0),
                    )
        c = contrasts(cases)
        if c["contrasts"] != coverage[role][arm]["contrasts"]:
            raise ValueError("sampler and audit disagree")
        result[role] = {
            "groups": c,
            "pairs": n,
            "cards": {vocab[k][1].removesuffix("_CARD"): v for k, v in counts.items()},
        }
    if (
        sum(x["pairs"] for x in result.values())
        != json.loads((OUT / arm / "V9/summary.json").read_text())["ranking"]["pairs"]
    ):
        raise ValueError("pair count mismatch")
    return result


if __name__ == "__main__":
    tasks = [(r, s, OUT / "census" / f"{r}-{s}.gz") for s in BLOCK for r in ROLES]
    public = contexts(tasks, json.loads((OUT / "profiles.json").read_text()))
    results = {arm: audit(arm, tasks, public) for arm in ARMS}
    Path("results/v93-contrast.json").write_text(
        json.dumps(results, sort_keys=True, indent=2) + "\n"
    )
    for arm, roles in results.items():
        for r, x in roles.items():
            print(arm, r, x["groups"], x["pairs"])
