"""Do within-menu preferences survive fresh autonomous play? Never used for fitting."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g8_data import mix
from g15_model import signal
from g16_conflict import change
from g17_collect import DATA, OUT, ROLES, TRAIN, WEIGHT, digest, read, write
from g17_data import LABELS
from g17_fit import RECEIPT


def winners(x):
    m = x >= np.max(x) - 1e-10
    return m / m.sum()


def reliability(y):
    """Compare a single stream's best action with a uniform draw in another stream."""
    if y.shape[0] != 2 or y.shape[1] < 2:
        raise ValueError("two streams and at least two options required")
    top = np.stack([winners(a) for a in y])
    own = np.sum(top * y, axis=1) - y.mean(1)
    held = np.sum(top[::-1] * y, axis=1) - y.mean(1)
    i, j = np.triu_indices(y.shape[1], 1)
    d = y[:, i] - y[:, j]
    mask = np.all(np.abs(d) > 1e-8, axis=0)
    same = (d[0] * d[1] > 0) & mask
    return {
        "own": own.mean(),
        "held": held.mean(),
        "all_pairs": len(i),
        "strict_pairs": mask.sum(),
        "same_order": same.sum(),
        "both_constant": np.all(np.ptp(y, axis=1) < 1e-8),
    }


def conflict(z, support, mapped):
    base = int(np.argmax(z))
    if not mapped[base] or support[base] >= np.max(support[mapped]) - 1e-6:
        return None
    a = np.zeros_like(support, dtype=float)
    a[mapped] = winners(support[mapped])
    a[base] -= 1
    return a


def menu(raw, x, z, opts, pay, targets):
    u = signal(np.asarray(x))
    mask = np.asarray([k == 17 and str(v) in targets for k, v in opts])
    p, q, _ = change(np.asarray(raw), u, mask, WEIGHT)
    _, strong, _ = change(np.asarray(raw), u, mask, 2 * WEIGHT)
    np.testing.assert_allclose(q, np.exp(mix(z)), atol=2e-6, rtol=0)
    # These are one-decision changes. All later decisions still use the same parent.
    diff = conflict(np.asarray(raw), u, mask)
    out = Counter(menus=1, disagreements=int(diff is not None))
    out["policy_tv"] = 0.5 * np.abs(q - p).sum()
    for name, j in (("win", 0), ("reward", 2)):
        y = pay[:, :, j]
        out.update({name + "_" + k: float(v) for k, v in reliability(y).items()})
        out[name + "_prior"] = (y @ (q - p)).mean()
        out[name + "_double"] = (y @ (strong - q)).mean()
        if diff is None:
            continue
        d = y @ diff
        out[name + "_delta"] = d.mean()
        for k, b in (
            ("both_better", np.all(d > 1e-8)),
            ("both_worse", np.all(d < -1e-8)),
            ("opposite", d.min() < -1e-8 and d.max() > 1e-8),
        ):
            out[name + "_" + k] = int(b)
    return out


def summarize(groups):
    raw = sum(groups.values(), Counter())
    # Counter.__add__ drops negative values, so sum numeric columns explicitly.
    cols = sorted(set().union(*groups.values()))
    data = np.array([[c[k] for k in cols] for c in groups.values()], dtype=float)
    n = len(groups)
    rng = np.random.default_rng(173)
    boot = data[rng.integers(n, size=(5000, n))].sum(1)
    arrays = dict(zip(cols, np.vstack([data.sum(0), boot]).T, strict=True))

    def interval(field, denominator="menus"):
        num, den = arrays.get(field), arrays.get(denominator)
        if num is None or den is None or not den[0]:
            return None
        sample = num[1:][den[1:] > 0] / den[1:][den[1:] > 0]
        return [num[0] / den[0], *np.quantile(sample, [0.025, 0.975])]

    result = {
        "openings": n,
        "menus": raw["menus"],
        "disagreements": raw["disagreements"],
        "policy_tv": interval("policy_tv"),
    }
    for name in ("win", "reward"):
        row = {k: interval(name + "_" + k) for k in ("own", "held", "prior", "double")}
        row["delta"] = interval(name + "_delta", "disagreements")
        row["agreement"] = interval(name + "_same_order", name + "_strict_pairs")
        for k in (
            "all_pairs",
            "strict_pairs",
            "same_order",
            "both_constant",
            "both_better",
            "both_worse",
            "opposite",
        ):
            row[k] = int(raw[name + "_" + k])
        result[name] = row
    return result


def main():
    receipt = json.loads(RECEIPT.read_text())
    if receipt["records"] != digest(OUT / "receipts.json"):
        raise ValueError("different training labels")
    manifest = json.loads((OUT / "receipts.json").read_text())
    targets = graph()["targets"]
    groups = {h: defaultdict(Counter) for h in (*ROLES, "all")}
    for s in TRAIN:
        for h in ROLES:
            f = DATA / f"{h}-{s}.gz"
            label = LABELS / (f.stem + ".json")
            if manifest[f.stem] != digest(label):
                raise ValueError("unverified outcomes")
            info = json.loads(label.read_text())
            if info["inputs"][0] != digest(f):
                raise ValueError("different trajectories")
            g, *_ = read(f)
            for p, (i, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
                if i != p[-1]:
                    raise ValueError("menu order")
                if str(i) not in info["roots"]:
                    continue
                pay = np.asarray(info["roots"][str(i)])
                row = menu(raw, x, z, p[2], pay, targets)
                for k in (h, "all"):
                    groups[k][s].update(row)
    report = {h: summarize(rows) for h, rows in groups.items()}
    write(
        Path("results/graph17-reliability.json"),
        {"training": digest(RECEIPT), "paired_seed_bootstrap": 5000, "stats": report},
    )
    print(report["all"])


if __name__ == "__main__":
    main()
