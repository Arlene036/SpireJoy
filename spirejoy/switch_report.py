"""Frozen outcome criteria on new A10 starts, plus retrospective transfer tests."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from match_report import cluster, high_turnover
from pulse_report import assess
from pulse_reward import REFERENCE
from replica_probe import BLOCKS
from soft_fit import check
from soft_window import summarize
from switch_collect import ROOT
from switch_coverage import coverage, extension
from switch_fit import ARMS, validated
from switch_probe import FILES
from switch_reward import KNOTS, Relay, normalize, overlap
from switch_trial import PANEL_NEW, POLICIES, exports, validate_split
from switch_window import summarize_autoplay
from v9_collect import ACTOR, ROLES, digest
from vector_report import games

ENDPOINTS = ("supplier", "payoff", "overlap", "calibrated", "J", "return_relay")


def measure(role, path, starts=PANEL_NEW):
    rule = Relay(role)
    rows, meta = assess(role, path, starts)
    meta.pop("old_score")
    meta.pop("mean_reward")
    wins, high = Counter(), Counter()
    auto, high_auto = Counter(), Counter()
    for g, r in zip(games(path, role, starts), rows, strict=True):
        if "fork" in g or g["won"] != r["win"]:
            raise ValueError("unmatched full run")
        obs = summarize(g)
        wins.update(obs)
        perspective = summarize_autoplay(g)
        auto.update(perspective)
        if r["high"]:
            high.update(obs)
            high_auto.update(perspective)
        s, t = overlap(g)
        m = (s + t) / 2
        c = normalize(m, rule.reference)
        r.update(
            supplier=s,
            payoff=t,
            overlap=m,
            calibrated=c,
            return_relay=0.2 * r["win"] + 0.8 * (0.6 * r["J"] + 0.4 * c),
        )
    meta["automatic"] = {"wins": dict(auto), "high": dict(high_auto)}
    meta["window"] = {"wins": dict(wins), "high": dict(high)}
    meta["per_start"] = {k: sum(r[k] for r in rows) / len(rows) for k in ENDPOINTS}
    if meta["wins"]:
        meta["win_means"].update(
            {k: sum(r[k] for r in rows) / meta["wins"] for k in ENDPOINTS}
        )
    return rows, meta


def deltas(left, right, endpoints=ENDPOINTS):
    def array(data):
        return np.array(
            [[[r[k] for k in endpoints] for r in data[role]] for role in ROLES],
            dtype=float,
        ).mean(0)

    delta = array(right) - array(left)
    indices = np.random.default_rng(96544).integers(len(delta), size=(5000, len(delta)))
    limits = np.quantile(delta[indices].mean(1), [0.025, 0.975], axis=0)
    return {
        k: {"mean": float(delta[:, i].mean()), "interval": limits[:, i].tolist()}
        for i, k in enumerate(endpoints)
    }


def report():
    validate_split()
    training = {k: validated(k) for k in ARMS}
    if any(x["training"] != training["win"]["training"] for x in training.values()):
        raise ValueError("inconsistent inputs")
    probe = json.loads((ROOT / "probe.json").read_text())
    if probe["actors"] != {k: digest(p) for k, p in FILES.items()} or probe[
        "inputs"
    ] != [digest(ROOT / f"answers{i}.json") for i in range(len(BLOCKS))]:
        raise ValueError("stale probe")
    audit = json.loads((ROOT / "audit.json").read_text())
    if any(
        audit["pooled"]["counts"][k] != training["win"]["training"][k]
        for k in ("menus", "options")
    ):
        raise ValueError("incorrect discovery batch")
    out = {
        "training": training,
        "coverage": coverage(training["win"]["training"]["sample_sha256"]),
        "untuned_extension": extension(),
        "panel": [PANEL_NEW.start, PANEL_NEW.stop - 1],
        "collector": digest(ACTOR),
        "calibration": digest(REFERENCE),
        "recurrence": digest(KNOTS),
        "actors": {},
        "roles": {},
        "probe": probe,
        "audit": audit,
        "pairs": {},
    }
    comm = json.loads(Path("results/cover.json").read_text())
    rows = {k: {} for k in POLICIES}
    for arm in POLICIES:
        path = ROOT / ("eval-" + arm)
        files = exports(arm)
        check(path, files, PANEL_NEW, "eval")
        out["actors"][arm] = [digest(p) for p in files]
        for role in ROLES:
            stats = out["roles"].setdefault(
                role, {"community": comm["roles"][role]["community"], "policies": {}}
            )
            rows[arm][role], stats["policies"][arm] = measure(role, path)
    for a, b in [(k, "relay") for k in POLICIES if k != "relay"] + [
        ("win", "pulse"),
        ("start", "win"),
    ]:
        out["pairs"][f"{b}_vs_{a}"] = {
            "pooled": cluster(rows[a], rows[b]),
            "per_start": deltas(rows[a], rows[b]),
            **{role: high_turnover(rows[a][role], rows[b][role]) for role in ROLES},
        }
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
