"""Predict on fresh draft screens before using their continuation outcomes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from curve_trial import ROOT as CURVE
from match_trial import RANK
from match_trial import ROOT as MATCHED
from pulse_fit import ARMS, EVAL, STARTS
from pulse_reward import REFERENCE, Pulse
from pulse_schedule import ROOT as COVER
from v8_collect import BASE
from v9_collect import (
    CAL,
    PANEL,
    PARENT,
    ROLES,
    TEST,
    collect,
    digest,
    train_starts,
    weights,
)
from v9_data import decode, load_parent, pairs
from video_rules_audit import check_manifest

ROOT = Path("runs/replica")
BLOCKS = (range(96810000, 96810008), range(96810008, 96810016))
PUBLIC = (
    "cat",
    "cont",
    "sec",
    "tok_flags",
    "cls_tok",
    "cls_kind",
    "pool_tok",
    "pool_vid",
    "pool_w",
    "n_tok",
    "n_classes",
    "n_pool",
    "dtype",
    "is_combat",
)
POLICIES = {
    "instinct": BASE,
    "parent": weights(PARENT)[0],
    "cover": weights(COVER / "pulse")[0],
    "cover_win": weights(COVER / "win")[0],
    "cubic_cover": weights(CURVE / "cover" / "pulse")[0],
    "cubic_matched": weights(CURVE / "matched" / "pulse")[0],
    "joint_win": weights(MATCHED / "win")[0],
    "joint_rule": weights(MATCHED / "pulse")[0],
    "rank_win": weights(RANK / "win")[0],
    "rank_rule": weights(RANK / "pulse")[0],
}


def check_blocks():
    busy = set().union(CAL, PANEL, TEST, EVAL, STARTS, train_starts(0, 0))
    for starts in BLOCKS:
        if busy.intersection(starts):
            raise ValueError("attempted to reuse an opening")
        busy.update(starts)


def group(index):
    if index not in range(len(BLOCKS)):
        raise ValueError("unknown block")
    check_blocks()
    path = ROOT / f"batch{index}"
    manifest = check_manifest(path, "train", BLOCKS[index])
    if manifest[1:] != [digest(f) for f in weights(PARENT)]:
        raise ValueError("collection policy differs")
    return path, manifest


def public(row):
    return {k: row[k] for k in PUBLIC}


def scores(model, rows):
    import torch

    from v8_model import pack

    values = []
    with torch.inference_mode():
        for i in range(0, len(rows), 24):
            batch = rows[i : i + 24]
            z = model.policy(pack(batch))
            for r, logits in zip(batch, z, strict=True):
                v = logits[: r["n_classes"]]
                if not torch.isfinite(v).all():
                    raise ValueError("non-finite score")
                values.append(v.tolist())
    return values


def predict(index, policies=POLICIES, *, answer_root=ROOT):
    """Read only binary public inputs. No outcome files or forced indices."""
    import torch

    from v8_model import read_policy

    torch.set_num_threads(2)
    path, manifest = group(index)
    out = answer_root / f"answers{index}.json"
    if out.exists():
        raise FileExistsError(out)
    keys = []
    rows = []
    hashes = {}
    for role in ROLES:
        for start in BLOCKS[index]:
            file = path / f"{role}-{start}.bin"
            if not file.with_suffix(".gz").is_file():
                raise ValueError("unfinished trajectory")
            hashes[file.stem] = digest(file)
            for row in decode(file):
                if row["dtype"] == 10 and not row["is_combat"]:
                    keys.append(f"{file.stem}-{row['index']}")
                    rows.append(public(row))
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("invalid decision list")
    by_actor = {k: scores(read_policy(p)[0].eval(), rows) for k, p in policies.items()}
    doc = {
        "source": manifest,
        "inputs": hashes,
        "actors": {k: digest(p) for k, p in policies.items()},
        "keys": keys,
        "scores": by_actor,
    }
    # Never silently overwrite answers after inspecting a rollout.
    with out.open("x") as f:
        json.dump(doc, f, allow_nan=False)
    print(index, "sealed", len(keys), digest(out), flush=True)


def checked_predictions(index, policies=POLICIES, *, answer_root=ROOT):
    path, manifest = group(index)
    out = answer_root / f"answers{index}.json"
    doc = json.loads(out.read_bytes())
    if doc["source"] != manifest or doc["actors"] != {
        k: digest(p) for k, p in policies.items()
    }:
        raise ValueError("changed sources")
    files = [(k, s, path / f"{k}-{s}.gz") for k in ROLES for s in BLOCKS[index]]
    if doc["inputs"] != {p.stem: digest(p.with_suffix(".bin")) for _, _, p in files}:
        raise ValueError("changed public inputs")
    if set(doc["scores"]) != set(policies) or len(set(doc["keys"])) != len(doc["keys"]):
        raise ValueError("bad answer manifest")
    answers = {
        k: dict(zip(doc["keys"], values, strict=True))
        for k, values in doc["scores"].items()
    }
    return files, answers


def records(index, policies=POLICIES, *, answer_root=ROOT):
    tasks, answers = checked_predictions(index, policies, answer_root=answer_root)
    rules = {k: Pulse(k) for k in ROLES}
    for task in tasks:
        role, start, file = task
        _, rows, _, grids = load_parent(task, None, taste=rules[role])
        for i, y in grids.items():
            key = f"{file.stem}-{i}"
            z = {k: np.array(s[key]) for k, s in answers.items()}
            if any(
                v.shape != (y.shape[1],) or not np.isfinite(v).all() for v in z.values()
            ):
                raise ValueError("invalid policy scores")
            if not np.allclose(z["parent"], rows[i]["logits"], atol=0.003, rtol=0):
                raise ValueError("prediction row mismatch")
            yield role, start, y, z


def held_out_selector(returns):
    """Select on all but one policy stream and score only the hidden stream.

    Average over ties to avoid accidental preferences due to menu position.
    This is an analysis of noisy labels, never a policy input.
    """
    if len(returns) != 4 or not np.isfinite(returns).all():
        raise ValueError("four streams required")
    scores = []
    for i in range(len(returns)):
        other = np.delete(returns, i, axis=0).mean(0)
        scores.append(returns[i, other == other.max()].mean())
    return float(np.mean(scores))


def metric(y, z, alpha):
    """Four simulated draws per option. Outcomes are always from the parent continuation."""
    u = y @ np.array([1 - alpha, alpha])
    a = int(np.argmax(z))
    p = np.exp(z - z.max())
    p /= p.sum()
    selected = pairs(y, alpha)
    certain = [(i, j) for i, j in selected if y[:, [i, j], 0].all()]
    return Counter(
        {
            "roots": 1,
            "decisive": int(p[a] >= 0.99),
            "missed_top": int(any(j == a for i, j in selected)),
            "missed_top_below_one_pct": int(
                any(j == a and p[i] < 0.01 for i, j in selected)
            ),
            "confident_miss": int(p[a] >= 0.99 and any(j == a for i, j in selected)),
            "selector": held_out_selector(u),
            "comparisons": len(selected),
            "agreed": sum(int(z[i] > z[j]) for i, j in selected),
            "always_win": len(certain),
            "style_agreed": sum(int(z[i] > z[j]) for i, j in certain),
            "wins": int(y[:, a, 0].sum()),
            "trials": len(u),
            "style_sum": float(y[:, a, 1].sum()),
            "payoff": float(u[:, a].mean()),
            "uniform": float(u.mean()),
            "best_in_sample": float(u.mean(0).max()),
        }
    )


def contrast(items, arm, baseline, alpha):
    """Bootstrap by opening index. Keep all acts and both characters together."""
    totals = {}
    counts = Counter()
    for _, start, y, z in items:
        u = y @ np.array([1 - alpha, alpha])
        a, b = (int(np.argmax(z[k])) for k in (arm, baseline))
        totals.setdefault(start, np.zeros(3))
        delta = float((u[:, a] - u[:, b]).mean())
        totals[start] += np.array(
            [1, delta, float(y[:, a, 0].mean() - y[:, b, 0].mean())]
        )
        if a != b:
            counts["changed"] += 1
            counts["better" if delta > 0 else "worse" if delta < 0 else "tie"] += 1
            both = np.all(y[:, [a, b], 0] == 1, axis=1)
            counts["paired_wins"] += int(both.sum())
            counts["style_higher"] += int((y[both, a, 1] > y[both, b, 1]).sum())
            counts["style_lower"] += int((y[both, a, 1] < y[both, b, 1]).sum())
    m = np.stack(list(totals.values()))
    idx = np.random.default_rng(96817).integers(len(m), size=(5000, len(m)))
    draws = m[idx].sum(1)
    return {
        "counts": dict(counts),
        "clusters": len(m),
        **{
            key: {
                "delta": float(m[:, i].sum() / m[:, 0].sum()),
                "interval": np.quantile(
                    draws[:, i] / draws[:, 0], [0.025, 0.975]
                ).tolist(),
            }
            for i, key in enumerate(["payoff", "win"], 1)
        },
    }


def summary(items):
    d = {}
    for k in (*ROLES, "pooled"):
        group = [x for x in items if k == "pooled" or x[0] == k]
        if not group:
            raise ValueError("missing character")
        d[k] = {}
        for objective, alpha in ARMS.items():
            metrics = {}
            for arm in POLICIES:
                total = Counter()
                for _, _, y, z in group:
                    total.update(metric(y, z[arm], alpha))
                metrics[arm] = dict(total)
            d[k][objective] = {
                "models": metrics,
                "effects": {
                    a + "_minus_" + b: contrast(group, a, b, alpha)
                    for a, b in [
                        ("cover", "instinct"),
                        ("cubic_cover", "cover"),
                        ("cubic_matched", "joint_rule"),
                        ("cubic_cover", "cover_win"),
                        ("cubic_matched", "joint_win"),
                        ("rank_rule", "joint_rule"),
                        ("joint_rule", "joint_win"),
                        ("rank_rule", "rank_win"),
                        ("rank_rule", "instinct"),
                    ]
                },
            }
    return d


def report(ids):
    # Require every answer set before reading the first simulated outcome.
    for i in ids:
        checked_predictions(i)
    items = [x for i in ids for x in records(i)]
    return {
        "blocks": len(ids),
        "menus": len(items),
        "continuations": sum(y.shape[0] * y.shape[1] for _, _, y, _ in items),
        "answers": [digest(ROOT / f"answers{i}.json") for i in ids],
        "actors": {k: digest(p) for k, p in POLICIES.items()},
        "sources": [group(i)[1] for i in ids],
        "rule": digest(REFERENCE),
        "scores": summary(items),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["collect", "predict", "audit"])
    cli.add_argument("--block", type=int, choices=(0, 1))
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    check_blocks()
    ids = list(range(len(BLOCKS))) if args.block is None else [args.block]
    if args.action == "audit":
        print(json.dumps(report(ids), indent=2, allow_nan=False))
    else:
        for index in ids:
            if args.action == "collect":
                collect(
                    ROOT / f"batch{index}",
                    weights(PARENT),
                    BLOCKS[index],
                    "train",
                    args.jobs,
                )
            else:
                predict(index)
