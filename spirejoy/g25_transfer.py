"""How often do new root targets, gradients, actual decisions and suffix returns differ?"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g8_data import views
from g15_probe import choices, inputs
from g21_collect import BASE, ROOT, TRAIN, digest, read, write
from g21_collect import OUT as PREFIX
from g22_signal import cluster
from g24_learning import collect, summarize
from g24_sample import OUT as PREV
from g25_conflict import compare
from g25_credit import continuation
from g25_run import ACTORS, OUT, ROLES, relation
from g25_signal import decision, panel

COLUMNS = [
    "greedy_win",
    "greedy_utility",
    "mixed_win",
    "mixed_utility",
    "sampled_win",
    "sampled_raw",
    "sampled_utility",
]


def direction():
    import torch

    from g17_towers import group

    sets = []
    for folder, report in [(PREV, "graph24-guide"), (OUT, "graph25-credit")]:
        src = folder / "guide/guide.grad"
        if (
            digest(src)
            != json.loads(Path("results", report + ".json").read_text())["grad"]
        ):
            raise ValueError("gradient file mismatch")
        sets.append(torch.load(src, weights_only=True, map_location="cpu"))
    a, b = sets
    if a.keys() != b.keys():
        raise ValueError("different trained parameters")
    states = [
        torch.load(ROOT / k / "joint.pt", map_location="cpu", weights_only=True)[
            "model"
        ]
        for k in (BASE, ACTORS["guide"], ACTORS["credit"])
    ]
    result = {}
    for tower in ("draft", "build", "combat"):
        names = [k for k in a if ("draft" if "draft_out" in k else group(k)) == tower]
        x, y = (torch.cat([g[k].flatten() for k in names]).double() for g in sets)
        init, old, new = (
            torch.cat([v[k].flatten() for k in names]).double() for v in states
        )
        a0, a1 = old - init, new - init
        result[tower] = {
            "gradient_ratio": float(y.norm() / x.norm()),
            "update_cos": float(torch.nn.functional.cosine_similarity(a0, a1, dim=0)),
            "update_ratio": float(a1.norm() / a0.norm()),
            "update_difference": float((old - new).norm() / a0.norm()),
            "n": len(names),
            "cos": float(torch.nn.functional.cosine_similarity(x, y, dim=0)),
            "change_over_original": float((x - y).norm() / x.norm()),
        }
        if tower == "combat" and not torch.equal(x, y):
            raise ValueError("combat gradient changed from draft-only intervention")
    return result


def infer(pair):
    models = {**ACTORS, "parent": BASE}
    results = {}
    for k in models:
        spec = (
            relation(k)
            if k in ACTORS
            else json.loads((ROOT / BASE / "relation.json").read_text())
        )
        variants = choices(pair, k, ["full", "off"], actors=models, relation=spec)
        for mode, v in variants.items():
            results[k if mode == "full" else k + "Off"] = v
    return results


def roots():
    raw, ref, _, old, new, other = panel()
    meta, menus, keys = [], [], []
    for j, h in enumerate(ROLES):
        for s in TRAIN:
            tag = f"{h}-{s}"
            src = PREFIX / "start" / (tag + ".gz")
            g = read(src)[0]
            rows, m = views(g, h, s, src.with_suffix(".bin"), Counter())
            for x in rows[0]:
                i = x["index"]
                key = (j, s), i
                if key in old:
                    meta.append((x, np.zeros_like(x["logits"])))
                    menus.append(m[i])
                    keys.append(key)
    if not len(keys) == len(old) == len(set(keys)):
        raise ValueError("missing parent decision")
    predictions = infer(inputs(meta, menus))
    result = {}
    for j, h in enumerate(ROLES):
        stats = Counter()
        idx, evidence = [], []
        tables = defaultdict(lambda: defaultdict(list))
        for d, (key, menu) in enumerate(zip(keys, menus, strict=True)):
            (_, s), i = key
            if key[0][0] != j:
                continue
            p = {k: int(v[d].argmax()) for k, v in predictions.items()}
            g, a = p["guide"], p["credit"]
            curve = continuation(raw[f"{h}-{s}"][str(i)], ref[h])
            idx.append(d)
            evidence.append(np.column_stack([curve, other[key]]))
            stats.update(
                menus=1,
                changed=int(a != g),
                changed_off=int(p["creditOff"] != p["guideOff"]),
                changed_skip=int((menu[1][a][0] == 18) != (menu[1][g][0] == 18)),
                changed_target=int(
                    not np.array_equal(decision(old[key]), decision(new[key]))
                ),
                changed_both=int(
                    a != g
                    and not np.array_equal(decision(old[key]), decision(new[key]))
                ),
            )
            for k, choice in p.items():
                if len(predictions[k][d]) != len(curve):
                    raise ValueError("different option mask")
                tables[k][s].append(np.r_[curve[choice], other[key][choice]])
        arrays = {
            k: np.stack([np.mean(v[s], axis=0) for s in TRAIN])
            for k, v in tables.items()
        }
        result[h] = {
            "counts": stats,
            "conflict": compare(
                {k: [v[i] for i in idx] for k, v in predictions.items()},
                [set() for _ in idx],
                evidence,
                COLUMNS,
            ),
            "means": {k: v.mean(0).tolist() for k, v in arrays.items()},
            "credit_guide": cluster(arrays["credit"] - arrays["guide"]),
        }
    return result


def main():
    import torch

    torch.set_num_threads(2)
    gradients = direction()
    first = roots()
    batch, observed, records = collect()
    scores = infer(batch)
    err = max(
        float(np.max(np.abs(a - b)))
        for a, b in zip(observed, scores["parent"], strict=True)
    )
    if err > 0.003:
        raise ValueError("parent drift")
    follow = summarize(records, scores)
    follow_conflict = {}
    for h in ROLES:
        # Omit the alternative location sampled only by the earlier random arm.
        ix = [
            i
            for i, (hero, bucket, *_) in enumerate(records)
            if hero == h and bucket != "random"
        ]
        follow_conflict[h] = compare(
            {k: [v[i] for i in ix] for k, v in scores.items()},
            [records[i][2] for i in ix],
            [records[i][4] for i in ix],
            ["greedy_win", "greedy_raw", "greedy_utility"],
        )
    prior = json.loads(Path("results/graph24-learning.json").read_text())["panels"]
    for area in prior:
        for category, groups in prior[area].items():
            for k in ["guide", "win", "parent"]:
                if groups[k] != follow[area][category][k]:
                    raise ValueError("control drift")
    write(
        Path("results/graph25-transfer.json"),
        {
            "gradients": gradients,
            "first": first,
            "columns": COLUMNS,
            "follow_conflict": follow_conflict,
            "second": follow,
            "max_error": err,
        },
    )


if __name__ == "__main__":
    main()
