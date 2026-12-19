"""Can the same roles forecast *relative return* rather than a combat event?

This is an offline, linear diagnostic. It supplies no reward or action to the agent.
Fit on the first set of forced choices and freeze before scoring both executors.
"""

import json
from pathlib import Path

import numpy as np

from g6_run import graph
from g11_eval import wait_for
from g17_collect import DATA
from g17_collect import TRAIN as OLD
from g17_data import LABELS
from g18_collect import OUT, ROLES, TRAIN, digest, read, write
from g18_data import receipt
from g18_typed import vocabulary


def centered(x):
    return x - x.mean(0, keepdims=True)


def records(src, training, g, links):
    folder = DATA if training else OUT / "guide"
    seeds = OLD if training else TRAIN
    if not training:
        wait_for(receipt(src))
        data = json.loads((OUT / src / "labels.json").read_text())
    for seed in seeds:
        for h in ROLES:
            tag = f"{h}-{seed}"
            if training:
                y = json.loads((LABELS / (tag + ".json")).read_text())
            else:
                y = data[tag]
            file = folder / (tag + ".gz")
            if (
                digest(file) != y["inputs" if training else "files"][0]
                and src != "stale"
            ):
                raise ValueError("different history")
            run = read(file)[0]
            for p, (i, deck, _, raw, x, _) in zip(run["picks"], run["kg"], strict=True):
                if str(i) not in y["roots"]:
                    continue
                if i != p[-1]:
                    raise ValueError("menu drift")
                vals = np.asarray(y["roots"][str(i)])
                if vals.shape != (2, len(raw), 3):
                    raise ValueError("missing action")
                f = []
                ids = []
                for j, (k, v) in enumerate(p[2]):
                    name = g["targets"].get(str(v)) if k == 17 else None
                    groups = [[], []]
                    for held in deck:
                        if held == name:
                            continue
                        for d, pair in enumerate(((name, held), (held, name))):
                            groups[d].extend(links.get(pair, []))
                    f.append(
                        [
                            k == 18,
                            bool(name),
                            np.clip((raw[j] - max(raw)) / 6, -2, 0),
                            deck.count(name),
                            *x[j],
                            *map(len, groups),
                        ]
                    )
                    ids.append(groups)
                yield (
                    seed,
                    h,
                    centered(np.array(f, float)),
                    ids,
                    centered(vals.mean(0)[:, [0, 2]]),
                )


def design(rows, codes, w):
    result = []
    for _, _, x, ids, _ in rows:
        if codes is None:
            result.append(x)
            continue
        features = np.zeros((len(x), w * 2))
        for a, groups in enumerate(ids):
            for d, edges in enumerate(groups):
                for edge in edges:
                    features[a, d * w + codes[edge]] = 1.0
        result.append(np.c_[x, centered(features)])
    return np.vstack(result)


def regress(train, test, codes, w):
    y = np.vstack([z[-1] for z in train])
    x = design(train, codes, w)
    coef = np.linalg.solve(x.T @ x + 4 * np.eye(x.shape[1]), x.T @ y)
    return design(test, codes, w) @ coef


def report(first, test, codes):
    rng = np.random.default_rng(185)
    variants = [None, codes, *[rng.permutation(codes) for _ in range(32)]]
    y = np.vstack([z[-1] for z in test])
    preds = np.stack([regress(first, test, c, int(codes.max() + 1)) for c in variants])
    splits = np.cumsum([len(z[-1]) for z in test])[:-1]
    mse = np.stack(
        [a.mean(1) for a in np.split((preds - y) ** 2, splits, axis=1)], axis=1
    )
    veto = np.stack(
        [
            y0[np.argmax(z, axis=1), np.arange(2)]
            for z, y0 in zip(
                np.split(preds, splits, axis=1), np.split(y, splits), strict=True
            )
        ],
        axis=1,
    )
    result = {}
    for role in (*ROLES, "all"):
        keep = [j for j, (_, h, *_) in enumerate(test) if role in ("all", h)]
        seeds, idx = np.unique([test[i][0] for i in keep], return_inverse=True)
        b = rng.integers(len(seeds), size=(5000, len(seeds)))

        def interval(x, idx=idx, b=b):
            z = np.bincount(idx, weights=x)[b].sum(1) / np.bincount(idx)[b].sum(1)
            return [float(x.mean()), *np.quantile(z, [0.025, 0.975]).tolist()]

        result[role] = {"menus": len(keep)}
        for c, k in enumerate(("win", "reward")):
            loss = mse[:, keep, c]
            top = veto[:, keep, c]
            result[role][k] = {
                "errors": loss.mean(1)[:2].tolist(),
                "improvement": interval(loss[0] - loss[1]),
                "top_gain": interval(top[1] - top[0]),
                "shuffles_as_good": int((loss.mean(1)[2:] <= loss[1].mean()).sum()),
            }
    return result


if __name__ == "__main__":
    g = graph()
    links, codes, _ = vocabulary(g)
    first = list(records("base", True, g, links))
    table = {}
    for src in ("guide", "stale"):
        test = list(records(src, False, g, links))
        if src == "guide":
            shared = test
        elif [(s, h, x.tolist(), v) for s, h, x, v, _ in test] != [
            (s, h, x.tolist(), v) for s, h, x, v, _ in shared
        ]:
            raise ValueError("different test inputs")
        table[src] = report(first, test, codes)
        print(src, table[src]["all"], flush=True)
    write(Path("results/graph18-gain.json"), table)
