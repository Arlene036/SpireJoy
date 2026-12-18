"""Unseen continuation randomness on seen training menus, all legal options."""

from collections import Counter
from pathlib import Path

import numpy as np

from g8_data import score
from g9_collect import BASE, DATA, ROLES, digest, planned, read, split, verify, write
from g11_support import validate
from g12_collect import CHECK, MORE, TRAIN_REPS, VALID_REPS, check, plan
from g12_probe import all_scores
from joyrm.joy16 import Joy16RewardModel
from v9_data import decode


def records(hashes):
    judge = Joy16RewardModel()
    initial = planned()
    for key, row in plan().items():
        i = row["idx"]
        hero = key.split("-")[0]
        f = BASE / (key + ".gz")
        g, *first = read(f)
        verify(g, first)
        if first[0]["fork"][0] != i:
            first = split(g, read(DATA / f.name), initial[key])[i]
        new = read(MORE / f.name)
        end = read(CHECK / f.name)
        hashes[key] = digest(CHECK / f.name)
        check(g, i, new, TRAIN_REPS)
        check(g, i, end, VALID_REPS)
        j = next(j for j, p in enumerate(g["picks"]) if p[-1] == i)
        act, _, opts, _, _ = g["picks"][j]
        z, held = g["kg"][j][-1], g["kg"][j][1]
        raw = next(r for r in decode(f.with_suffix(".bin")) if r["index"] == i)
        pay = np.array([score(b, judge) for b in first + new + end]).reshape(
            6, len(opts), 2
        )
        yield hero, raw, (held, opts, act), np.asarray(z), pay


def gain(y, z):
    """Weighted concordance over fresh non-tied comparisons. Larger is better."""
    if y.shape != (2, len(z), 2):
        raise ValueError("two validation streams required")
    value = y.mean(0)[:, 1]
    d = np.maximum(0, value[:, None] - value[None, :])
    positive = z[:, None] - z[None, :]
    return {
        "total": float(d.sum()),
        "correct": float(d[positive > 0].sum() + 0.5 * d[positive == 0].sum()),
    }


def main():
    import torch

    torch.set_num_threads(2)
    hashes = {}
    rows = list(records(hashes))
    report = {h: {"support": Counter(), "policy": {}, "contrast": {}} for h in ROLES}
    for n in sorted({len(r[3]) for r in rows}):
        batch = [x for x in rows if len(x[3]) == n]
        pred = all_scores(
            [(r, np.zeros(n)) for _, r, *_ in batch], [m for _, _, m, *_ in batch]
        )
        for j, (h, _, _, z, y) in enumerate(batch):
            d = report[h]
            d["support"].update(
                roots=1,
                legal=n,
                seen=4 * n,
                held_out=2 * n,
                high=int(z.max() - np.partition(z, -2)[-2] >= 3),
            )
            logits = {k: v[j] for k, v in pred.items()}
            logits.update(parent=z, two=y[:2, :, 1].mean(0), four=y[:4, :, 1].mean(0))
            picks = {k: int(a.argmax()) for k, a in logits.items()}
            # Validation rows are never passed to the model or the training table.
            comparison = np.stack([y[:2].mean(0), y[2:4].mean(0), *y[4:]])
            for k, v in validate(comparison, picks["parent"], picks).items():
                v.update(gain(y[4:], logits[k]))
                d["policy"].setdefault(k, Counter()).update(v)
            for a, b in [
                ("joint", "off"),
                ("joint", "bypass"),
                ("joint", "focus"),
                ("joint", "win"),
                ("joint", "direct"),
                ("double", "joint"),
                ("four", "two"),
            ]:
                values = validate(comparison, picks[b], {a: picks[a]})[a]
                d["contrast"].setdefault(a + "-" + b, Counter()).update(values)
    write(Path("results/graph12-branches.json"), {"roles": report, "files": hashes})
    print({h: r["support"] for h, r in report.items()})


if __name__ == "__main__":
    main()
