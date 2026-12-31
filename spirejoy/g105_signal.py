"""Separate evidence from battle forks, draft forks and unassisted complete starts."""

from collections import Counter, defaultdict

import numpy as np

from g65_panel import paired
from g103_late import summarize


def splits(batches, hero):
    groups = defaultdict(Counter)
    seen = defaultdict(set)
    hit = defaultdict(set)
    for ix, b in enumerate(batches):
        for label, a in b["all_forks"].items():
            h, kind = label.split("/")
            if h != hero:
                continue
            candidates = [p for p in b["paired"][::2] if p[0] == h and p[3] == kind]
            key = (
                kind
                if kind in ("lead1", "lead2", "early", "middle", "late")
                else "fresh"
            )
            if key != "fresh" and len(candidates) != 1:
                raise ValueError("missing root")
            for g in [key, key + str(ix // 6)] if key in ("lead2", "late") else [key]:
                groups[g].update(a)
                seen[g].update(p[1] for p in candidates)
                if key != "fresh":
                    groups[g]["prefix_actions"] += candidates[0][4]
                    if a["fork_wins"]:
                        hit[g].add(candidates[0][1])
    for key, values in groups.items():
        values["openings"] = len(seen[key])
        if key != "fresh":
            values["won_origins"] = len(hit[key])
    return groups


def draft(records, hero):
    """Compare skip to mean take on four paired streams, with leave-one-stream-out decisions."""
    groups = defaultdict(Counter)
    held = defaultdict(lambda: defaultdict(list))
    for b in records:
        for r in b["outcomes"]:
            if r["hero"] != hero:
                continue
            phase = r["phase"]
            types = np.asarray(r["kinds"])
            i = types == 18
            if i.sum() != 1 or not (types == 17).any() or set(types) - {17, 18}:
                continue
            n = r["options"]
            values = np.asarray(r["values"]).reshape(4, n, 6)
            v = values[:, :, 0] + values[:, :, 1]
            d = (v[:, i].ravel() - v[:, ~i].mean(1)) / 2
            z = groups[phase]
            z.update(
                menus=1,
                skip_selected=int(i[r["chosen"]]),
                skip_better=int(d.mean() > 1e-5),
                skip_consistent=int(d.min() > 1e-5),
                skip_worse=int(d.max() < -1e-5),
                uncertain=int(d.min() <= 1e-5 and d.max() >= -1e-5),
            )
            for j, row in enumerate(values):
                keep = np.arange(4) != j
                rank = v[keep].mean(0)
                gain = row[rank >= rank.max() - 1e-7].mean(0) - row.mean(0)
                vote = np.sign(d[keep].mean())
                held[phase][r["opening"]].append([*gain, d[j] * vote])
    for phase, entries in held.items():
        a = np.stack([np.mean(v, axis=0) for v in entries.values()])
        groups[phase]["unique"] = len(a)
        groups[phase]["leave_out"] = {
            name: paired(a[:, i])
            for i, name in (
                (0, "won"),
                (1, "joy"),
                (2, "acts"),
                (5, "next"),
                (6, "skip_signed_gain"),
            )
        }
    return dict(groups)


def conflicts(log, hero):
    """Single-stream combat fork diagnostics. No tie counts as a strict conflict."""
    out = defaultdict(Counter)
    for b in log:
        for key, cell in b["transfer"]["combat_roots"].items():
            h, kind = key.split("/")
            if h != hero:
                continue
            w, j, c, _ = zip(*cell["outcomes"], strict=True)
            if None in c or not (0 in c and 1 in c):
                continue
            if any(x and not y for x, y in zip(w, c, strict=True)):
                raise ValueError("won after losing")
            d = np.asarray(w) + j
            margin = d[np.asarray(c) == 1].max() - d[np.asarray(c) == 0].max()
            out[kind].update(
                split=1,
                clear_better=int(margin > 1e-7),
                loss_better=int(margin < -1e-7),
                tie=int(abs(margin) <= 1e-7),
                all_fail=int(not any(w)),
                loss_better_no_w=int(not any(w) and margin < -1e-7),
            )
    return dict(out)


def analyze(log, heroes):
    late = summarize([x for b in log for x in b["outcomes"] if x["phase"] == "late"])
    return {
        h: {
            "roots": splits(log, h),
            "conflict": conflicts(log, h),
            "draft": draft(log, h),
            "late": late[h],
        }
        for h in heroes
    }
