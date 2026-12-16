"""Evaluate the frozen Instinct policy on the V3 confirmation seeds. No fitting."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from panel import check
from v2_env import ROLES, ROOT, batch, load, run, store
from v2_report import summarize
from v2_train import digest
from v3_confirm import BASE, CAND, CONFIRM
from v3_data import D
from v3_distill import teacher_rows
from v3_fit import utility
from v3_report import summary

ORIGINAL = BASE.parent / "instinct"


def collect(c, s):
    f = ORIGINAL / f"{c}-{s}.gz"
    if not f.exists():
        d = run(c, s)
        d["hash"] = digest(Path("net.e2ew"))
        store(f, d)
    return c, s


def audit_targets():
    """Hold everything fixed and compare the first alternative to best-of-k."""
    result = {}
    for d, j, arms in teacher_rows():
        if len(arms[1]) == 1:
            result["ordinary_used"] = result.get("ordinary_used", 0) + int(
                any(utility(r) for a in arms for r in a)
            )
            continue
        source = result.setdefault(d["role"], Counter())
        assert len(arms) == 2 and len(arms[0]) == 1
        assert all(
            r["path"][j]["tokens"] == d["path"][j]["tokens"] for a in arms for r in a
        )
        u = utility(d)
        alt = [utility(r) for r in arms[1]]
        source.update(
            total=1,
            used=int(max(u, max(alt)) > 0),
            first_better=int(alt[0] > u),
            best_better=int(max(alt) > u),
            included_only_with_extra_rollouts=int(u == alt[0] == 0 and max(alt) > 0),
        )
    return result


def paired(a, b):
    diff = np.array(
        [
            int(y["outcome"] == "won") - int(x["outcome"] == "won")
            for x, y in zip(a, b, strict=True)
        ]
    )
    ci = np.quantile(
        np.random.default_rng(82721).choice(diff, (20000, len(a))).mean(1),
        [0.025, 0.975],
    )
    sizes = [
        len(y["deck"]) - len(x["deck"])
        for x, y in zip(a, b, strict=True)
        if x["outcome"] == y["outcome"] == "won"
    ]
    return {
        "gained": int((diff > 0).sum()),
        "lost": int((diff < 0).sum()),
        "win_delta": float(diff.mean()),
        "paired_bootstrap_95": ci.tolist(),
        "shared_wins": len(sizes),
        "mean_deck_delta_shared": round(mean(sizes), 3) if sizes else None,
    }


def compare():
    check()
    assert len(set(CONFIRM)) == len(CONFIRM) == 32
    hashes = {
        name: digest(path)
        for name, path in [("instinct", Path("net.e2ew")), ("v2", ROOT / "blend.pt")]
    }
    hashes["upside"] = (
        digest(D / "joint170.pt") + "-0.14-0.8-" + digest(D / "upside.pt")
    )
    reference = json.loads(Path("results/upside-confirm.json").read_text())
    out = {"checkpoints": hashes, "branch_audit": audit_targets()}
    for c in ROLES:
        row = {}
        groups = {}
        for arm, folder in [("instinct", ORIGINAL), ("v2", BASE), ("upside", CAND)]:
            group = [load(folder / f"{c}-{s}.gz") for s in CONFIRM]
            for seed, d in zip(CONFIRM, group, strict=True):
                assert (d["role"], d["seed"]) == (c, seed) and d["outcome"] in (
                    "lost",
                    "won",
                )
                assert d.get("stamp", d.get("hash")) == hashes[arm] and not d.get(
                    "soft", False
                )
                if arm == "instinct":
                    assert all(p["selected"] == p["teacher"] for p in d["path"])
            sr = summary(group, c)
            if arm != "instinct":
                assert sr == reference[c]["v3" if arm == "upside" else "v2"]
            metrics, _, _, _ = summarize(group)
            row[arm] = {
                **sr,
                **{
                    k: round(metrics[k], 5)
                    for k in [
                        "skip",
                        "shop_remove_per_run",
                        "proxy",
                        "dead",
                        "repeat",
                        "peak",
                        "pace",
                    ]
                },
            }
            groups[arm] = group
        row["vs_instinct"] = {
            arm: paired(groups["instinct"], groups[arm]) for arm in ("v2", "upside")
        }
        row["upside_vs_v2"] = paired(groups["v2"], groups["upside"])
        out[c] = row
    return out


if __name__ == "__main__":
    batch(collect, [(c, s) for s in CONFIRM for c in ROLES], 7)
    Path("results/paired-architecture.json").write_text(
        json.dumps(compare(), indent=2) + "\n"
    )
