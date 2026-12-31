"""Post-hoc matched offers. Is the actor more inclined to keep adding cards?"""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g69_policy import policy
from g97_nav import probabilities
from g100_fresh import INDEX
from g100_graph import trace
from g103_audit import actor
from g103_draft import CACHE
from g103_play import stamp
from v8_collect import digest

ACTORS = ("practice", "fixed", "control", "full", "peak")
LABELS = ("old", "full", "peak")


def differences(r, y):
    kind = np.asarray(r["cls_kind"])
    if not (
        (kind == 18).sum() == 1
        and (kind == 17).any()
        and np.isin(kind, [17, 18]).all()
        and y[:, :, 6].all()
    ):
        return None
    a = y[:, kind == 18, :][:, 0] - y[:, kind == 17, :].mean(axis=1)
    # Evaluate an equally likely card, to remove the policy's card-order effect.
    return np.column_stack(
        (
            (a[:, 0] + a[:, 1]) / 2,
            (a[:, 0] + a[:, 7]) / 2,
            (a[:, 0] + a[:, 8]) / 2,
            a[:, 2],
            a[:, 2:5].mean(1),
        )
    )


def study(rows, probs, gaps):
    if not rows or not np.isfinite(probs).all():
        raise ValueError("bad sample")
    x = np.stack(gaps)
    v = x.mean(1)
    return {
        "n": len(rows),
        "same_order": {k: paired(probs[:, j]) for j, k in enumerate(ACTORS)},
        "delta": {k: paired(probs[:, j] - probs[:, 2]) for j, k in enumerate(ACTORS)},
        "skip_minus_uniform_card": {
            k: paired(v[:, j]) for j, k in enumerate((*LABELS, "next", "three"))
        },
        "skip_beats_mean": {
            k: int((v[:, j] > 1e-7).sum()) for j, k in enumerate(LABELS)
        },
        "all_streams_prefer_skip": {
            k: int((x[:, :, j] > 1e-7).all(1).sum()) for j, k in enumerate(LABELS)
        },
        "all_streams_prefer_card": {
            k: int((x[:, :, j] < -1e-7).all(1).sum()) for j, k in enumerate(LABELS)
        },
    }


def intercept(before, after):
    if not ((before > 0) & (before < 1) & (after > 0) & (after < 1)).all():
        raise ValueError("invalid mass")
    distance = np.log(after / (1 - after)) - np.log(before / (1 - before))
    centered = distance - distance.mean()
    return {
        "delta_log_odds": paired(distance),
        "lower": int((after < before).sum()),
        "std": float(distance.std()),
        "constant_fraction": float(1 - centered @ centered / (distance @ distance))
        if distance @ distance
        else None,
    }


def decomposition(row, y, p, q):
    """Isolate a gate change and a conditional ranking change on the same menu."""
    skip = row["cls_kind"] == 18
    card = ~skip
    a = p[card] / p[card].sum()
    b = q[card] / q[card].sum()
    w, old, c, s, t, _, _, full, peak = y.mean(0).T
    targets = np.stack(
        [(w + old) / 2, (w + full) / 2, (w + peak) / 2, c, (c + s + t) / 3], axis=1
    )
    gap = targets[skip][0] - a @ targets[card]
    gate = float((q - p)[skip][0]) * gap
    ranking = q[card].sum() * ((b - a) @ targets[card])
    if not np.allclose(gate + ranking, (q - p) @ targets, atol=3e-6):
        raise ValueError("inconsistent gate split")
    return np.array([gap, gate, ranking])


def main():
    rows = trace(2)
    with np.load(CACHE, allow_pickle=False) as f:
        labels = [f[str(r["opening"])] for r in rows]
    gaps = []
    selected = []
    active = []
    for r, y in zip(rows, labels, strict=True):
        if not np.array_equal(r["returns"], y[:, :, :7]):
            raise ValueError("different root")
        gap = differences(r, y)
        if gap is not None:
            selected.append(r)
            active.append(y)
            gaps.append(gap)
    out = []
    distributions = {}
    # Graph modifies the distribution given take. Skip mass is invariant.
    with torch.no_grad():
        for k in ACTORS:
            model = actor(k)
            p = probabilities(
                lambda b, e, net=model: policy(net, b, e, "split")[0], selected
            )
            distributions[k] = p
            out.append(
                [
                    float(a[list(r["cls_kind"]).index(18)])
                    for r, a in zip(selected, p, strict=True)
                ]
            )
    matrix = np.array(out).T
    result = {}
    for h in HEROES:
        for act in (0, 1, 2):
            ids = [
                j
                for j, r in enumerate(selected)
                if h == r["hero"] and (not act or r["act"] == act)
            ]
            result[h + "/" + str(act)] = study(
                [selected[j] for j in ids], matrix[ids], [gaps[j] for j in ids]
            )
            panel = result[h + "/" + str(act)]
            panel["intercept"] = intercept(matrix[ids, 2], matrix[ids, 3])
            effects = np.stack(
                [
                    decomposition(
                        selected[j],
                        active[j],
                        distributions["control"][j],
                        distributions["full"][j],
                    )
                    for j in ids
                ]
            )
            panel["decomposition"] = {
                arm: {
                    name: paired(effects[:, m, n])
                    for n, name in enumerate((*LABELS, "next", "three"))
                }
                for m, arm in enumerate(("skip_minus_conditional", "gate", "ranking"))
            }
    data = {
        "index": digest(INDEX),
        "source": digest(Path(__file__)),
        "actors": {k: stamp(k) for k in ACTORS},
        "groups": result,
    }
    Path("results/graph103-stop.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
