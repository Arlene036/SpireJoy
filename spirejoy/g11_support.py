"""Validate graph-sensitive draft decisions on two fresh continuations of each repeated state.

These are new policy RNG streams on previously observed training menus. The two
deep models use those streams and are deliberately excluded from this check.
"""

from collections import Counter
from pathlib import Path

import numpy as np

from g8_data import score
from g9_collect import BASE, DATA, ROLES, planned, read, split, verify, write
from g11_extra import EXTRA, checked, schedule
from g11_probe import predict
from joyrm.joy16 import Joy16RewardModel
from v9_data import decode


def repeated():
    judge = Joy16RewardModel()
    plan = planned()
    for key, i in schedule().items():
        role = key.split("-")[0]
        f = BASE / (key + ".gz")
        g, *orig = read(f)
        verify(g, orig)
        more = read(EXTRA / f.name)
        checked(g, i, more)
        first = (
            orig
            if orig[0]["fork"][0] == i
            else split(g, read(DATA / f.name), plan[key])[i]
        )
        j = next(j for j, p in enumerate(g["picks"]) if p[-1] == i)
        act, _, opts, _, _ = g["picks"][j]
        held, z = g["kg"][j][1], g["kg"][j][-1]
        raw = next(r for r in decode(f.with_suffix(".bin")) if r["index"] == i)
        pay = np.array([score(b, judge) for b in first + more]).reshape(4, len(opts), 2)
        yield role, raw, (held, opts, act), np.asarray(z), pay


def validate(y, base, picks):
    if y.ndim != 3 or y.shape[0] != 4 or y.shape[2] != 2:
        raise ValueError("four streams and both outcomes required")
    out = {}
    for name, a in picks.items():
        train = y[:2, a] - y[:2, base]
        test = y[2:, a] - y[2:, base]
        out[name] = Counter(
            roots=1,
            changed=int(base != a),
            train=float(train[:, 1].mean()),
            independent=float(test[:, 1].mean()),
            wins=float(test[:, 0].mean()),
            improved=int(test[:, 1].mean() > 1e-6),
            worse=int(test[:, 1].mean() < -1e-6),
            both_better=int(test[:, 1].min() > 1e-6),
            both_worse=int(test[:, 1].max() < -1e-6),
        )
    return out


def main():
    import torch

    torch.set_num_threads(2)
    rows = list(repeated())
    summary = {r: {"coverage": Counter(), "values": {}, "swaps": {}} for r in ROLES}
    for n in sorted({len(r[3]) for r in rows}):
        batch = [r for r in rows if len(r[3]) == n]
        meta = [(r, np.zeros(n)) for _, r, *_ in batch]
        pred = predict(meta, [m for _, _, m, _, _ in batch], ["joy", "win", "split"])
        for j, (h, _, _, z, y) in enumerate(batch):
            item = summary[h]
            base = int(z.argmax())
            item["coverage"].update(
                roots=1,
                branches=2 * n,
                legal=n,
                high_margin=int(z.max() - np.partition(z, -2)[-2] >= 3),
            )
            picks = {k: int(v[j].argmax()) for k, v in pred.items()}
            # Optimistic comparator chosen on the first two streams only. Never trained.
            picks["max_train"] = int(y[:2, :, 1].mean(0).argmax())
            for name, stats in validate(y, base, picks).items():
                item["values"].setdefault(name, Counter()).update(stats)
            for k, control in [
                ("joy", "off"),
                ("split", "swap"),
                ("split", "splitoff"),
                ("split", "joy"),
            ]:
                d = validate(y, picks[control], {k: picks[k]})[k]
                item["swaps"].setdefault(k + "-" + control, Counter()).update(d)
    write(Path("results/graph11-branches.json"), summary)
    print({k: v["coverage"] for k, v in summary.items()})


if __name__ == "__main__":
    main()
