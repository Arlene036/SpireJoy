"""Validate the complete branch grid before constructing any optimization target."""

import gzip
import json
from collections import Counter
from itertools import combinations

import numpy as np

from v8_collect import ROLES
from v8_fork import REPS, path, schedule, verify


def finish(menu, practice):
    root = menu["root"]
    n = len(root["logits"])
    if n < 2 or root["is_combat"] or root["dtype"] != 10 or not 0 <= root["a"] < n:
        raise ValueError("Invalid reward menu")
    if any(len(xs) != n for xs in (root["cls_tok"], root["cls_kind"], menu["offers"])):
        raise ValueError("Missing legal classes")
    grid = menu["grid"]
    expected = {(rep, a) for rep in range(REPS) for a in range(n)}
    if set(grid) != expected:
        raise ValueError("Incomplete or unequal branch budgets")
    for (rep, _), result in grid.items():
        if result["practice"] != (rep == 0 and menu["act"] == practice):
            raise ValueError("Unexpected practice trajectory")
        if result["end"]["outcome"] not in ("won", "lost"):
            raise ValueError("Invalid terminal")
    menu["outcomes"] = np.array(
        [
            [int(grid[r, a]["end"]["outcome"] == "won") for a in range(n)]
            for r in range(REPS)
        ]
    )
    return menu


def parse(lines, role, start, practice):
    menus = []
    menu = None
    pending = []
    done = None
    for p in lines:
        if done is not None:
            raise ValueError("Rows after terminal")
        if "cb" in p:
            if not menu or p["cb"] != menu["root"]["cb"] + len(pending) + 1:
                raise ValueError("Missing suffix action or leaked forced root")
            pending.append(p)
        elif "branch" in p:
            key = (p["rep"], p["branch"])
            if not menu or key in menu["grid"]:
                raise ValueError("Duplicate branch or missing root")
            sizes = [
                sum(r["is_combat"] == flag for r in pending) for flag in (False, True)
            ]
            if sizes != (p["end"]["counts"] if p["practice"] else [0, 0]):
                raise ValueError("Incorrect suffix sample count")
            menu["grid"][key] = dict(p, rows=pending)
            pending = []
        elif "root" in p:
            if pending:
                raise ValueError("Unterminated branch")
            menu = dict(p, role=role, grid={})
            menus.append(menu)
        elif p.get("done"):
            done = p
        else:
            raise ValueError("Unknown fork record")
    if not done or pending or (done["role"], int(done["start"])) != (role, start):
        raise ValueError("Unfinished or mismatched run")
    if done["outcome"] not in ("won", "lost"):
        raise ValueError("Aborted prefix")
    expected = [
        (i + 1, b)
        for i, (a, b) in enumerate(zip(done["visits"], done["offsets"], strict=True))
        if a > b
    ]
    if [(m["act"], m["ordinal"]) for m in menus] != expected:
        raise ValueError("Menu selection departed from schedule")
    return [finish(m, practice) for m in menus]


def runs(split, *, practice_only=False):
    verify("sample")
    for role, start, part, practice in schedule():
        if part == split and (not practice_only or practice):
            with gzip.open(path("sample", role, start)) as f:
                yield from parse(map(json.loads, f), role, start, practice)


def practice_episodes(menus):
    for m in menus:
        for p in m["grid"].values():
            if p["practice"] and p["rows"]:
                yield p["rows"], m["role"], float(p["end"]["outcome"] == "won")


def strict_pairs(outcomes):
    """Return (better, worse) only for a strict win contrast in both matched streams."""
    if len(outcomes) != REPS:
        raise ValueError("Unexpected number of repeats")
    return [
        (i, j)
        for i in np.flatnonzero(outcomes.min(0) == 1)
        for j in np.flatnonzero(outcomes.max(0) == 0)
    ]


def coverage(menus):
    stats = {}
    for role in ROLES:
        counts = Counter()
        offered, natural, practice, ranked = set(), set(), set(), set()
        for m in menus:
            if m["role"] != role:
                continue
            y = m["outcomes"]
            root = m["root"]
            z = np.asarray(root["logits"])
            prob = np.exp(z - z.max())
            prob /= prob.sum()
            n = len(z)
            # Count distinct IDs within the visited panel, without any card list.
            use = {i for pair in strict_pairs(y) for i in pair}
            counts["ranked_options"] += len(use)
            for a, (kind, item) in enumerate(
                zip(root["cls_kind"], m["offers"], strict=True)
            ):
                if kind != 17:
                    continue
                offered.add(item)
                if a == root["a"]:
                    natural.add(item)
                if m["grid"][0, a]["practice"]:
                    practice.add(item)
                if a in use:
                    ranked.add(item)
            counts["menus"] += 1
            counts["act_" + str(m["act"])] += 1
            counts["menus_with_skip"] += int(18 in root["cls_kind"])
            counts["legal"] += n
            counts["attempted"] += len({a for _, a in m["grid"]})
            counts["continuations"] += len(m["grid"])
            counts["low_mass"] += int((prob < 1e-4).sum())
            counts["low_mass_won_twice"] += int(((prob < 1e-4) & (y.min(0) == 1)).sum())
            counts["all_won"] += int(y.min() == 1)
            counts["all_lost"] += int(y.max() == 0)
            counts["two_or_more_robust_winners"] += int((y.min(0) == 1).sum() >= 2)
            counts["alt_won_both_parent_lost_both"] += int(
                y[:, z.argmax()].max() == 0 and y.min(0).max() == 1
            )
            top = int(z.argmax())
            skips = [i for i, k in enumerate(root["cls_kind"]) if k == 18]
            if root["cls_kind"][top] == 17 and skips:
                counts["parent_prefers_card_over_skip"] += 1
                if y[:, top].min() == 1:
                    counts["parent_card_won_twice"] += 1
                    counts["skip_also_won_twice"] += int(
                        any(y[:, j].min() == 1 for j in skips)
                    )
            counts["strict_menus"] += int(bool(strict_pairs(y)))
            counts["strict_pairs"] += len(strict_pairs(y))
            counts["possible_pairs"] += n * (n - 1) // 2
            counts["opposing_pairs"] += sum(
                bool((y[:, i] - y[:, j]).prod() < 0)
                for i, j in combinations(range(n), 2)
            )
            counts["practice_branches"] += sum(
                int(p["practice"]) for p in m["grid"].values()
            )
        counts["distinct_offered"] = len(offered)
        counts["distinct_parent_sampled"] = len(natural)
        counts["distinct_practice"] = len(practice)
        counts["distinct_ranked"] = len(ranked)
        stats[role] = dict(counts)
    return stats
