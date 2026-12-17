"""Choose one menu per natural run using only equality of anonymous tokens."""

import json
from collections import Counter
from pathlib import Path

from pulse_fit import STARTS, SWEEP
from v9_collect import PARENT, ROLES, collect, digest, read, weights
from video_rules_audit import check_manifest

ROOT = Path("runs/cover")
SELECTED = ROOT / "scheduled"


def schedule(screens):
    """Deterministic one-menu-per-start coverage proposal, independent of picks."""
    if any(not row for row in screens):
        raise ValueError("empty start")
    order = sorted(range(len(screens)), key=lambda r: len(screens[r]))
    candidates = []
    for shift in range(max(1, len(order))):
        rotated = order[shift:] + order[:shift]
        candidates.append(_cover(screens, rotated))
        candidates.append(_cover(screens, rotated[::-1]))
    return max(candidates, key=lambda pair: pair[0])[1]


def _cover(screens, order):
    selected = [0] * len(screens)
    counts = Counter()
    for r in order:
        row = screens[r]
        gains = [sum(counts[t] == 0 for t in menu) for menu in row]
        selected[r] = gains.index(max(gains))
        counts.update(row[selected[r]])
    while True:
        changed = False
        for r, row in enumerate(screens):
            old = selected[r]
            counts.subtract(row[old])
            gains = [sum(counts[t] == 0 for t in menu) for menu in row]
            if max(gains) > gains[old]:
                selected[r] = gains.index(max(gains))
                changed = True
            counts.update(row[selected[r]])
        if not changed:
            return sum(v > 0 for v in counts.values()), selected


def candidates(trace, *, match_act=False):
    game, *branches = trace
    original = {b["fork"][0] for b in branches}
    if len(original) != 1:
        raise ValueError("one sampled root required")
    acts = {i: a for a, _, _, _, i in game["picks"]}
    menus = {i: opts for _, _, opts, _, i in game["picks"]}
    index = original.pop()
    budget = len(menus[index])
    if sorted(b["fork"][3] for b in branches) != list(range(budget)):
        raise ValueError("incomplete sampled menu")
    return {
        i: {v for kind, v in opts if kind == 17}
        for i, opts in menus.items()
        if len(opts) == budget and (not match_act or acts[i] == acts[index])
    }


def planned_roots(source=SWEEP, *, match_act=False):
    if check_manifest(source, "sweep", STARTS)[1:] != [
        digest(f) for f in weights(PARENT)
    ]:
        raise ValueError("wrong behavior checkpoint")
    result = {}
    for role in ROLES:
        rows = {
            f"{role}-{s}": candidates(
                read(source / f"{role}-{s}.gz"), match_act=match_act
            )
            for s in STARTS
        }
        ids = schedule([list(row.values()) for row in rows.values()])
        result.update(
            {k: list(row)[i] for i, (k, row) in zip(ids, rows.items(), strict=True)}
        )
    return result


def verify_replay(original, actual, index):
    pool = candidates(original)
    candidates(actual)
    if original[0] != actual[0]:
        raise ValueError("natural path changed")
    if index not in pool or {b["fork"][0] for b in actual[1:]} != {index}:
        raise ValueError("wrong budget or root")
    if original[1]["fork"][0] == index and original != actual:
        raise ValueError("same intervention, different outcome")


def verify(source=SWEEP, dest=SELECTED, *, match_act=False):
    roots = planned_roots(source, match_act=match_act)
    if json.loads((dest / "roots.json").read_text()) != roots:
        raise ValueError("wrong replay plan")
    if check_manifest(dest, "sweep", STARTS)[1:] != [
        digest(f) for f in weights(PARENT)
    ]:
        raise ValueError("wrong replay checkpoint")
    for key, i in roots.items():
        original, replay = read(source / f"{key}.gz"), read(dest / f"{key}.gz")
        verify_replay(original, replay, i)
        if match_act and (
            i not in candidates(original, match_act=True)
            or replay[1]["fork"][1] != original[1]["fork"][1]
        ):
            raise ValueError("changed intervention act")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    collect(
        SELECTED, weights(PARENT), STARTS, "sweep", args.jobs, roots=planned_roots()
    )
    verify()
    print("verified all natural paths, menu budgets and interventions")
