"""Repair repeated draws in a menu schedule without reading card IDs or outcomes."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from v8_collect import digest


def signature(t):
    return t["hero"], t["family"], t["tag"]


def allocate(data, schedule, seed=145523):
    """Replace only duplicates; transfer a slot between acts only when required."""
    rng = Random(seed)
    sched = [{k: list(v) for k, v in b.items()} for b in schedule]
    seen = set()
    spare = defaultdict(list)
    missing = defaultdict(list)
    for batch in sched:
        for role, group in batch.items():
            for i, j in enumerate(group):
                if not 0 <= j < len(data) or role != data[j]["role"]:
                    raise ValueError("bad index or family")
                if j in seen:
                    spare[signature(data[j])].append((group, i))
                seen.add(j)
    for j, t in enumerate(data):
        if j not in seen:
            missing[signature(t)].append(j)
    for sig, pool in sorted(spare.items()):
        rng.shuffle(pool)
    for sig, ids in sorted(missing.items()):
        rng.shuffle(ids)
        while ids and spare[sig]:
            row, pos = spare[sig].pop()
            row[pos] = ids.pop()
    for (hero, family, act), ids in sorted(missing.items()):
        for j in ids:
            candidates = [
                s for s, pool in spare.items() if s[:2] == (hero, family) and pool
            ]
            if not candidates:
                raise ValueError("insufficient budget in hero/family")
            chosen = min(candidates, key=lambda s: (abs(act - s[2]), s[2]))
            row, pos = spare[chosen].pop()
            row[pos] = j
    if {j for batch in sched for group in batch.values() for j in group} != set(
        range(len(data))
    ):
        raise ValueError("incomplete")
    return sched


def main():
    import g140_train as fit
    from g26_eval import encode

    bank = fit.bank
    index = json.loads(bank.mark("train").read_text())
    rows = []
    for (_, hero, _, act, _), rec in fit.prior.records(
        bank.jobs("train"), index, bank.source("train"), bank
    ):
        for m in rec["menus"]:
            rows.append(
                {
                    "hero": hero,
                    "family": m["role"],
                    "tag": act,
                    "role": "draft" if m["role"] == "draft" else "combat",
                }
            )
    old = fit.plan(rows)
    updated = allocate(rows, old)
    changes = Counter()
    moves = Counter()
    coverage = {}
    for original, fixed in zip(old, updated, strict=True):
        for name, group in original.items():
            for a, b in zip(group, fixed[name], strict=True):
                if a == b:
                    continue
                x, y = signature(rows[a]), signature(rows[b])
                if x[:2] != y[:2]:
                    raise ValueError("changed role")
                changes[name] += 1
                if x != y:
                    moves[f"{x[0]}/{x[1]}/{x[2]}->{y[2]}"] += 1
    for name in ("combat", "draft"):
        cnt = Counter(i for t in old for i in t[name])
        after = Counter(i for t in updated for i in t[name])
        coverage[name] = {
            "seen": len(cnt),
            "corrected": len(after),
            "replaced": changes[name],
            "budget": cnt.total(),
        }
        if len(after) - len(cnt) != changes[name] or cnt.total() != after.total():
            raise ValueError("coverage drift")
    source = [bank.mark("train"), "g145_coverage.py", "g140_train.py", "g140_bank.py"]
    out = {
        "status": "schedule only",
        "coverage": coverage,
        "moves": moves,
        "source": {str(p): digest(Path(p)) for p in source},
    }
    Path("results/graph145-coverage.json").write_text(encode(out) + "\n")
    print(out)


if __name__ == "__main__":
    main()
