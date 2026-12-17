"""Post-fit sensitivity to equally sized inventory edits. No simulated human actions.

Make pairs by changing one existing inventory token and the matching pool
entry. All other input fields must be identical, including upgrade, type,
count, stage, original action mask, gold and player HP. Changing the ID
also selects its corresponding prior. These are input diagnostics only.
"""

import json
from collections import Counter, defaultdict

import numpy as np

from effect_rules import load_vocab
from pulse_report import strata
from replica_probe import BLOCKS, contrast, metric, predict, records, scores
from tempo_steps import LABEL, files_for
from tempo_trial import POLICIES, ROOT, actors
from v9_collect import PARENT, ROLES, digest, weights
from vector_report import matched

# These named contrasts are only ever read after rollout fitting.
CHECKS = {
    "Silent": [
        ("DECK", "BACKFLIP", "ACROBATICS", ("MASTER_PLANNER", "CORROSIVE_WAVE")),
        ("RELIC", "VAJRA", "SNECKO_SKULL", ("ENVENOM", "CORROSIVE_WAVE")),
    ],
    "Ironclad": [
        (
            "DECK",
            "INFLAME",
            "DARK_EMBRACE_CARD",
            ("EXHAUSTS_OTHER", "MULTIHIT", "THRASH", "STOKE"),
        )
    ],
}


def policies():
    paths = {"parent": weights(PARENT)[0]}
    for label in POLICIES:
        key = {"tempo": "rules", "win": "binary"}.get(label, label)
        paths[key] = actors(label)[-1]
    return paths


def swap(r, slots, ids, col, pattern):
    """Both views use one count-1 slot identical to observed reference tokens."""
    cat = r["cat"]
    main = cat[:, col]
    present = [j for j in slots if main[j] in ids]
    if len(present) > 1:
        return None
    for j in present or slots:
        old = main[j]
        if j in r["cls_tok"] or np.sum(main[slots] == old) != 1:
            continue
        if signature(r, j, col) != pattern:
            continue
        ix = np.flatnonzero(r["pool_vid"] == old)
        if len(ix) != 1 or r["pool_w"][ix[0]] != 1:
            continue
        variants = []
        for code in ids:
            row = dict(r, cat=cat.copy(), pool_vid=r["pool_vid"].copy())
            row["cat"][j, col] = code
            row["pool_vid"][ix[0]] = code
            variants.append(row)
        return variants
    return None


def signature(r, j, col):
    token = r["cat"][j].copy()
    token[col] = 0
    return token.tobytes(), r["cont"][j].tobytes(), int(r["tok_flags"][j])


def pairs(role, rows, prior):
    from v8_model import N

    c = N.C
    v = load_vocab()
    col = c.XC["X_ID_MAIN"]
    index = {x: i for i, x in v.items()}
    for section, a, b, names in CHECKS[role]:
        ids = [index[("card" if section == "DECK" else "relic", k)] for k in [a, b]]
        slots = [np.flatnonzero(r["sec"] == c.SEC[section]) for r in rows]
        patterns = defaultdict(Counter)
        for r, js in zip(rows, slots, strict=True):
            for j in js:
                old = r["cat"][j, col]
                if old not in ids:
                    continue
                if section == "DECK" and (
                    r["cat"][j, c.SCTX_SLOTS.index("upgraded")]
                    or round(5 * float(r["cont"][j, c.SCTX_C["COUNT"]])) != 1
                ):
                    continue
                patterns[old][signature(r, j, col)] += 1
        shared = patterns[ids[0]] & patterns[ids[1]]
        if not shared:
            raise ValueError("need two matching actual tokens")
        pattern = shared.most_common(1)[0][0]
        for r, js in zip(rows, slots, strict=True):
            opts = {i: o for i, (k, o) in enumerate(r["opts"]) if k == 17}
            skipped = [i for i, (k, _) in enumerate(r["opts"]) if k == 18]
            if len(skipped) != 1:
                continue
            hits = defaultdict(list)
            for i, o in opts.items():
                key = v[o][1].removesuffix("_CARD")
                if key in names:
                    hits[key].append(i)
                if (
                    "EXHAUSTS_OTHER" in names
                    and prior[o, c.PRIOR_COLUMNS.index("EXHAUSTS_OTHER")] > 0
                ):
                    hits["EXHAUSTS_OTHER"].append(i)
                if (
                    "MULTIHIT" in names
                    and prior[o, c.PRIOR_COLUMNS.index("HITS")] > 0.2 + 1e-6
                ):
                    hits["MULTIHIT"].append(i)
            if hits:
                views = swap(r, js, ids, col, pattern)
                if views:
                    yield a, b, hits, skipped[0], views


def effects(role, rows, nets):
    tests = list(pairs(role, rows, nets["parent"].prior.numpy()))
    output = defaultdict(dict)
    for key, net in nets.items():
        z = scores(net, [r for *_, pair in tests for r in pair])
        by_case = defaultdict(list)
        for i, (left, right, indices, skip, _) in enumerate(tests):
            x = np.array(z[2 * i : 2 * i + 2], float)
            logmass = x - x.max(1, keepdims=True)
            prob = np.exp(logmass)
            prob /= prob.sum(1, keepdims=True)
            for kind, idx in indices.items():
                case = left + "__" + right + "__" + kind
                margin = x[:, idx].mean(1) - x[:, skip]
                selected = np.isin(x.argmax(1), idx)
                by_case[case].append(
                    [*selected, *prob[:, idx].sum(1), margin[1] - margin[0]]
                )
        for case, raw in by_case.items():
            q = np.asarray(raw)
            output[case][key] = {
                "n": len(raw),
                "before": int(q[:, 0].sum()),
                "after": int(q[:, 1].sum()),
                "p0": float(q[:, 2].mean()),
                "p1": float(q[:, 3].mean()),
                "higher": int((q[:, 4] > 1e-6).sum()),
                "margin_delta": float(q[:, 4].mean()),
                "median": float(np.median(q[:, 4])),
            }
    return dict(output)


def observe(role, rows, nets):
    return {
        "rates": strata(role, rows, nets),
        "sensitivity": effects(role, rows, nets),
        "changes": {a: sum(r[a] != r["rules"] for r in rows) for a in nets},
    }


def run():
    files = policies()
    out = {"actors": {k: digest(v) for k, v in files.items()}, "inputs": []}
    for j in range(len(BLOCKS)):
        p = ROOT / f"answers{j}.json"
        if not p.is_file():
            predict(j, files, answer_root=ROOT)
        out["inputs"].append(digest(p))
    data = [r for j in range(len(BLOCKS)) for r in records(j, files, answer_root=ROOT)]
    out["test"] = {}
    for k in (*ROLES, "pooled"):
        sub = [t for t in data if k == "pooled" or t[0] == k]
        totals = {a: Counter() for a in files}
        for _, _, y, z in sub:
            for a in files:
                totals[a].update(metric(y, z[a], 0.8))
        out["test"][k] = {
            "n": len(sub),
            "totals": totals,
            "delta": contrast(sub, "rules", "binary", 0.8),
        }
    short = files_for(LABEL)[-1]
    out["matched_step_actor"] = digest(short)
    out["same"] = matched(
        policies={**files, LABEL: short}, projection=lambda f: f, observe=observe
    )
    (ROOT / "probe.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
