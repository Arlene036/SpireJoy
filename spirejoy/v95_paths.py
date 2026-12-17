"""Local greedy replays with a single head swap, only on observed divergent runs."""

import fcntl
import gzip
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from time import monotonic

from v9_collect import PANEL, ROLES, ROOT, digest, read, weights
from v9_score import fights, score
from v95_run import BASE, MODEL, OUT, PREV

EXE = OUT / "trace-build/release/examples/v9"
CACHE = OUT / "paths"
MODELS = (BASE, MODEL)


def first_change(a, b):
    for x, y in zip(a, b, strict=False):
        if x == y:
            continue
        if x[:2] != y[:2] or x[4] != y[4] or x[2] == y[2]:
            raise ValueError("unmatched action prefix")
        return x[0], x[1], x[4]
    if len(a) != len(b):
        raise ValueError("identical prefix with different terminal")
    return None


def cases():
    for role in ROLES:
        for s in PANEL:
            a, b = [read(root / "eval" / f"{role}-{s}.gz")[0] for root in (PREV, OUT)]
            if a != b:
                yield role, s, (a, b)


def play(task):
    role, s, other, menu = task
    f = CACHE / f"{role}-{s}-{other}-{menu}.gz"
    if not f.exists():
        alt = weights(MODELS[menu])[0] if other != menu else "-"
        raw = subprocess.check_output(
            [EXE, *weights(MODELS[other]), role, str(s), "audit", alt]
        )
        if "audit" not in json.loads(raw):
            raise ValueError("no trace from executable")
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
        tmp.replace(f)
    (record,) = read(f)
    actions = record.pop("audit")
    if len(actions) != record["end"]:
        raise ValueError("truncated trace")
    return record, actions


def summary(games):
    from v8_model import N

    cal = json.loads((ROOT / "calibration.json").read_text())
    kinds = {d.id: d.name for d in N.C.DECISION_TYPES}
    totals = {}
    for role in ROLES:
        diff = Counter()
        stats = {
            name: Counter() for name in ("control", "reward_only", "other_only", "full")
        }
        for r, s, archived in games:
            if role != r:
                continue
            results = {k: play((r, s, *k)) for k in product(range(2), repeat=2)}
            for i in (0, 1):
                if results[i, i][0] != archived[i]:
                    raise ValueError(f"stored trajectory changed {r}-{s}")
            primary = results[0, 0][1]
            dt, _, combat = first_change(primary, results[1, 1][1])
            if combat:
                raise ValueError("unexpected combat divergence")
            diff[kinds[dt]] += 1
            for key, label in zip(results, stats, strict=True):
                game, actions = results[key]
                changed = first_change(primary, actions)
                if (
                    changed
                    and key in ((0, 1), (1, 0))
                    and (
                        changed[2]
                        or (changed[0] == N.C.DT["CARD_REWARD"]) != bool(key[1])
                    )
                ):
                    raise ValueError("hybrid changed a frozen decision")
                w = int(game["won"])
                stats[label].update(
                    n=1,
                    changed=int(changed is not None),
                    wins=w,
                    ws=w * score(fights(game), cal, r)["S"],
                )
        totals[role] = {"first_change": diff, "runs": stats}
    return totals


def main():
    from v9_run import done

    if not all(done(m) for m in MODELS) or not (OUT / "evaluated").exists():
        raise ValueError("checkpoint missing")
    games = list(cases())
    manifest = [
        digest(EXE),
        *[digest(p) for m in MODELS for p in weights(m)],
        [[r, s] for r, s, _ in games],
    ]
    cfg = CACHE / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != manifest:
        raise ValueError("changed audit inputs")
    cfg.write_text(json.dumps(manifest))
    tasks = [(r, s, i, j) for r, s, _ in games for i, j in product(range(2), repeat=2)]
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(play, tasks), start=1):
            if i % 4 == 0:
                print(i, len(tasks), flush=True)
    result = summary(games)
    (OUT / "paths.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "audit.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = monotonic()
        main()
        print("elapsed", monotonic() - start)
