"""In-sample diagnosis of the fork supervision. Never select actors on these outcomes."""

from collections import Counter
from pathlib import Path

import numpy as np

from g8_data import score
from g9_collect import BASE, DATA, ROLES, TRAIN, planned, read, split, verify, write
from g10_probe import predict
from joyrm.joy16 import Joy16RewardModel
from v9_data import decode

DEST = Path("results/graph10-support.json")


def roots():
    plan = planned()
    judge = Joy16RewardModel()
    for s in TRAIN:
        for hero in ROLES:
            k = f"{hero}-{s}"
            p = BASE / (k + ".gz")
            g, *first = read(p)
            verify(g, first)
            groups = split(g, read(DATA / p.name), plan[k])
            other = {first[0]["fork"][0]: first}
            if other.keys() & groups.keys():
                raise ValueError("duplicate")
            raw = {
                r["index"]: r for r in decode(p.with_suffix(".bin")) if r["dtype"] == 10
            }
            for idx, bucket in {**other, **groups}.items():
                j = next(j for j, pick in enumerate(g["picks"]) if pick[-1] == idx)
                act, _, offers, _, _ = g["picks"][j]
                i, held, _, _, _, old = g["kg"][j]
                if i != idx:
                    raise ValueError("different root")
                pay = np.array([score(game, judge) for game in bucket]).reshape(
                    2, len(offers), 2
                )
                yield hero, raw[i], (held, offers, act), np.asarray(old), pay


def describe(table, group):
    totals = Counter()
    actors = {k: Counter() for k in table}
    for i, (old, y) in group.items():
        base = old.argmax()
        deltas = y[:, :, 1] - y[:, base, 1, None]
        # Compare an alternative selected on one stream on the OTHER stream.
        supported = np.flatnonzero(table["links"][i])
        supported = supported[supported != base]
        totals.update(
            roots=1,
            options=len(old),
            any_better=int(deltas.mean(0).max() > 1e-6),
            agree=int(np.any(deltas.min(0) > 1e-6)),
            linked_alt=int(bool(len(supported))),
            linked_better=int(np.any(deltas[:, supported].mean(0) > 1e-6)),
            linked_agree=int(np.any(deltas[:, supported].min(0) > 1e-6)),
            leader_reversals=int(
                np.any((deltas.min(0) < -1e-6) & (deltas.max(0) > 1e-6))
            ),
        )
        for a, b in [(0, 1), (1, 0)]:
            if len(supported) and deltas[a, supported].max() > 1e-6:
                best = supported[deltas[a, supported].argmax()]
                totals.update(
                    proposals=1,
                    replicated=int(deltas[b, best] > 1e-6),
                    lost=int(deltas[b, best] < -1e-6),
                    other_gain=float(deltas[b, best]),
                )
        for k, x in table.items():
            if k == "links":
                continue
            q = int(x[i].argmax())
            if q != base:
                d = deltas[:, q]
                actors[k].update(
                    changed=1,
                    better=int(d.mean() > 1e-6),
                    worse=int(d.mean() < -1e-6),
                    both=int(d.min() > 1e-6),
                    gain=float(d.mean()),
                )
    del actors["links"]
    return {"data": totals, "policies": actors}


def main():
    import torch

    torch.set_num_threads(2)
    data = list(roots())
    out = {}
    for n in sorted({len(x[3]) for x in data}):
        batch = [x for x in data if len(x[3]) == n]
        meta = [(r, np.zeros(n)) for _, r, *_ in batch]
        table, table_links = predict(meta, [m for _, _, m, *_ in batch])
        table["links"] = table_links
        out[n] = {}
        for h in ROLES:
            out[n][h] = {}
            for label, high in (("ge3", True), ("lt3", False)):
                selected = {
                    i: (z, y)
                    for i, (hero, _, _, z, y) in enumerate(batch)
                    if h == hero and ((z.max() - np.partition(z, -2)[-2] >= 3) == high)
                }
                stats = describe(table, selected)
                out[n][h][label] = stats
                print(n, h, label, stats["data"], flush=True)
    write(DEST, out)


if __name__ == "__main__":
    main()
