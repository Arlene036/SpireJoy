"""Evaluation after sampling. No card list or diagnostics flow into learning."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from v9_collect import ROLES, ROOT, read, train_starts
from v9_data import pairs
from v9_score import fights, score
from v91_collect import OUT, offered, reservoir, schedule, verify

DEST = Path("results")


def retrospective():
    """Counterfactual schedule, unchanged historical offers and zero new outcomes."""
    counts = {k: {r: Counter() for r in ROLES} for k in ("reservoir", "coverage")}
    seen = {r: set() for r in ROLES}
    rows = []
    for step in range(4):
        starts = train_starts(0, step)
        folder = ROOT / "r0" / f"{step:02d}" / ("initial" if step == 0 else "V9-data")
        records = {
            (r, s): read(folder / f"{r}-{s}.gz")[0] for s in starts for r in ROLES
        }
        new, _, _ = schedule(records, counts["coverage"], starts)
        for (r, s), g in records.items():
            old = set(reservoir(r, s, g["picks"]).values())
            for _, _, opt, _, idx in g["picks"]:
                ids = offered(opt)
                seen[r].update(ids)
                if idx in old:
                    counts["reservoir"][r].update(ids)
                if idx in new[r, s]:
                    counts["coverage"][r].update(ids)
        rows.append(
            {
                r: {"seen": len(seen[r]), **{k: len(x[r]) for k, x in counts.items()}}
                for r in ROLES
            }
        )
    return rows


def card(v, k):
    return v[k][1].removesuffix("_CARD")


def suffixes():
    """Visits in old autonomous continuations, counted separately from interventions."""
    v = load_vocab()
    results = {r: defaultdict(Counter) for r in ROLES}
    for n in range(4):
        d = ROOT / "r0" / f"{n:02d}" / ("initial" if n == 0 else "V9-data")
        for r in ROLES:
            for s in train_starts(0, n):
                _, *branches = read(d / f"{r}-{s}.gz")
                for g in branches:
                    for _, _, opts, c, _ in g["picks"]:
                        for ident in offered(opts):
                            stat = results[r][card(v, ident)]
                            stat["menus"] += 1
                            stat["picked"] += int(opts[c] == [17, ident])
    return results


def tables(folder):
    """Read each scheduled grid, validate the complete natural prefix and every action."""
    config = json.loads((folder / "config.json").read_text())
    menus = {(r, s): indices for r, s, indices in config[-1]}
    table = json.loads((ROOT / "calibration.json").read_text())
    result = {}
    for (r, s), indices in menus.items():
        p = folder / f"{r}-{s}.gz"
        record = read(OUT / "census" / p.name)[0]
        verify([(r, s, p)], {(r, s): record}, menus)
        _, *branches = read(p)
        for i in indices:
            part = [g for g in branches if g["fork"][0] == i]
            gs = [part[j :: part[0]["fork"][-1]] for j in range(part[0]["fork"][-1])]
            grid = np.zeros((4, len(gs), 2))
            for j, runs in enumerate(gs):
                for k, g in enumerate(runs):
                    w = int(g["won"])
                    grid[k, j] = w, w * score(fights(g), table, r)["S"]
            result[r, s, i] = (grid, gs)
    return result


def check_pairs(a, b):
    if a.shape != b.shape:
        raise ValueError("unmatched repeats")
    out = Counter(menus=1, options=a.shape[1])
    labels = pairs(a, 0.8)
    repeated = set(pairs(b, 0.8))
    for i, j in labels:
        d = 0.2 * (b[:, i, 0] - b[:, j, 0]) + 0.8 * (b[:, i, 1] - b[:, j, 1])
        split = ["all"]
        if a[:, [i, j], 0].all():
            split.append("train_both_won")
            if b[:, [i, j], 0].all():
                split.append("both_won_again")
        for k in split:
            out[k] += 1
            out[k + "_positive"] += int(d.mean() > 1e-10)
            out[k + "_negative"] += int(d.mean() < -1e-10)
            out[k + "_tied"] += int(abs(d.mean()) <= 1e-10)
            out[k + "_replicated"] += int((i, j) in repeated)
            out[k + "_reversed"] += int((j, i) in repeated)
            out[k + "_delta_sum"] += float(d.mean())
    return out


def confirm():
    train = tables(OUT / "train")
    holdout = tables(OUT / "confirm")
    result = {r: Counter() for r in ROLES}
    if len(holdout) != 12:
        raise ValueError("expected twelve presampled confirmation menus")
    for key, (b, _) in holdout.items():
        a = train[key][0]
        result[key[0]].update(check_pairs(a, b))
    return result


def detailed(g, name):
    """Trace matching boss plays and subsequent same-turn discard → autoplay events."""
    draws = 0
    discards = 0
    casts = 0
    matched = 0
    late = 0
    for b in g["bosses"].values():
        discarded = set()
        active = False
        last = -1
        for _, (turn, _, _, e) in b["events"]:
            if turn != last:
                discarded.clear()
                last = turn
            if (
                e[0] in ("draw", "discard")
                and name
                and e[2].removesuffix("_CARD") == name
            ):
                draws += int(e[0] == "draw")
                discards += int(e[0] == "discard")
            if e[0] == "play":
                if active and e[3] and e[1] in discarded:
                    matched += 1
                discarded.discard(e[1])
                if name and e[2].removesuffix("_CARD") == name:
                    active = True
                    casts += 1
                elif active:
                    late += 1
            elif e[0] == "discard" and active:
                discarded.add(e[1])
            elif e[0] in ("draw", "burn"):
                discarded.discard(e[1])
    return {
        "draws": draws,
        "discards": discards,
        "casts": casts,
        "auto_after": matched,
        "later_plays": late,
    }


def write(name, report):
    (DEST / f"v91-{name}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    write("history", retrospective())
    write("suffixes", suffixes())
    write("repeat", confirm())
