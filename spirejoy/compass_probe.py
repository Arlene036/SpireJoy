"""Same-menu decomposition and archived outcomes. No feedback to training."""

import json
from collections import Counter, defaultdict

import numpy as np

from compass_fit import check_pairs
from compass_trial import ARMS, ROOT, actors
from effect_rules import load_vocab
from replica_probe import BLOCKS, contrast, metric, predict, records, scores
from tempo_probe import observe
from v5_report import CARDS
from v9_collect import PARENT, ROLES, digest, weights
from vector_report import matched

# Keep historical aliases for vector_report. Both names without "full" use 1/8.
NAMES = {
    "instinct": "instinct",
    "tempo": "tempo",
    "full_win": "win",
    "full_rules": "rules",
    "binary": "weak_win",
    "rules": "weak_rules",
}
PAIRS = (
    ("rules", "binary"),
    ("full_rules", "full_win"),
    ("rules", "full_rules"),
    ("binary", "full_win"),
    ("rules", "tempo"),
    ("rules", "instinct"),
)


def policies():
    return {
        "parent": weights(PARENT)[0],
        **{alias: actors(label)[-1] for alias, label in NAMES.items()},
    }


def decompose(full, weak, beta):
    """Recover centered prior and correction from the two exports."""
    if not (0 < beta < 1):
        raise ValueError("need distinct positive retentions")
    prior = (np.asarray(full, float) - np.asarray(weak, float)) / (1 - beta)
    prior -= prior.mean()
    delta = np.asarray(full, float) - np.mean(full) - prior
    return prior, delta


def margins(role, rows, nets, full, weak):
    vocab = load_vocab()
    zs = [scores(nets[name], rows) for name in (full, weak)]
    groups = defaultdict(Counter)
    beta = ARMS[NAMES[weak]][1]
    for r, x, y in zip(rows, *zs, strict=True):
        if np.argmax(x) != r[full] or np.argmax(y) != r[weak]:
            raise ValueError("mismatched logits")
        p, d = decompose(x, y, beta)
        top = int(p.argmax())
        prob = np.exp(p - p.max())
        prob /= prob.sum()
        indexes = defaultdict(list)
        for j, (kind, token) in enumerate(r["opts"]):
            if kind == 18:
                indexes["SKIP"].append(j)
            elif kind == 17:
                name = vocab[token][1].removesuffix("_CARD")
                if name in CARDS[role]:
                    indexes[name].append(j)
        for name, idx in indexes.items():
            stats = groups[name]
            stats.update(
                offers=1,
                prior=int(top in idx),
                full=int(r[full] in idx),
                weak=int(r[weak] in idx),
                delta_alone=int(d.argmax() in idx),
            )
            if top in idx:
                continue
            lift = max(d[idx]) - d[top]
            stats.update(
                non_top=1,
                positive=int(lift > 1e-5),
                low_mass=int(prob[idx].sum() < 0.01),
                prior_gap=p[top] - max(p[idx]),
                lift=lift,
            )
    return dict(groups)


def diagnostic(role, rows, nets, *, pairs=PAIRS, decompose_pairs=PAIRS[2:4]):
    data = observe(role, rows, nets)
    data["pairwise"] = {}
    for a, b in pairs:
        s = Counter()
        for r in rows:
            i, j = r[a], r[b]
            kind = lambda ix, r=r: r["opts"][ix][0]
            s.update(
                menus=1,
                changed=int(i != j),
                tv=float(np.abs(np.subtract(r[a + "_p"], r[b + "_p"])).sum() * 0.5),
                from_skip=int(kind(j) == 18 and kind(i) != 18),
                to_skip=int(kind(i) == 18 and kind(j) != 18),
                low_mass=int(i != j and r[b + "_p"][i] < 0.01),
            )
        s["tv"] /= len(rows)
        data["pairwise"][a + "_vs_" + b] = dict(s)
    data["margins"] = {w: margins(role, rows, nets, f, w) for w, f in decompose_pairs}
    return data


def run():
    check_pairs()
    files = policies()
    collect_probes(ROOT, files, NAMES, PAIRS, diagnostic)


def collect_probes(root, files, names, pairs, audit):
    out = {
        "names": names,
        "actors": {k: digest(v) for k, v in files.items()},
        "inputs": [],
    }
    for j in range(len(BLOCKS)):
        path = root / f"answers{j}.json"
        if not path.is_file():
            predict(j, files, answer_root=root)
        out["inputs"].append(digest(path))
    data = [r for j in range(len(BLOCKS)) for r in records(j, files, answer_root=root)]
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
            "contrast": {a + "_vs_" + b: contrast(sub, a, b, 0.8) for a, b in pairs},
        }
    out["same"] = matched(policies=files, projection=lambda p: p, observe=audit)
    (root / "probe.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
