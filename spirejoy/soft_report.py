"""Matched 2×2 draft exploration and terminal objective study on one A10 panel."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from balance_tempo import tally
from match_report import cluster, high_turnover
from pulse_report import assess
from pulse_reward import REFERENCE
from replica_probe import BLOCKS, records
from soft_fit import ROOT, SCALE, SOURCE, SWEEP, actor_files, check, validated
from soft_probe import FILES, training_menus
from soft_trial import ARMS, PROBE, check_panel, verify_parity
from soft_window import summarize
from v8_collect import BASE
from v9_collect import ACTOR, ROLES, digest
from v9_data import pairs
from vector_report import games

PAIRS = {
    "reward_when_soft": ("soft_win", "soft_pulse"),
    "reward_when_cold": ("cold_win", "cold_pulse"),
    "soften_when_win": ("cold_win", "soft_win"),
    "soften_when_rule": ("cold_pulse", "soft_pulse"),
    "vs_instinct": ("instinct", "soft_pulse"),
}


def diagnostic(path, role, rows):
    wins = Counter()
    high = Counter()
    for g, r in zip(games(path, role, PROBE), rows, strict=True):
        if g["won"] != r["win"]:
            raise ValueError("unmatched run")
        obs = summarize(g)
        wins.update(obs)
        if r["high"]:
            high.update(obs)
    return {"wins": dict(wins), "high": dict(high)}


def interaction(rows):
    """Reward effect under softened exploration minus effect at unit scale."""

    def matrix(label):
        return np.array(
            [[[r["win"], r["high"]] for r in rows[label][k]] for k in ROLES],
            dtype=float,
        ).mean(0)

    innovation = (matrix("soft_pulse") - matrix("soft_win")) - (
        matrix("cold_pulse") - matrix("cold_win")
    )
    idx = np.random.default_rng(96830).integers(
        len(innovation), size=(5000, len(innovation))
    )
    draws = innovation[idx].mean(1)
    return {
        k: {
            "mean": float(innovation[:, j].mean()),
            "interval": np.quantile(draws[:, j], [0.025, 0.975]).tolist(),
        }
        for j, k in enumerate(["win", "high"])
    }


def draft_margins(items):
    """Was a previously rejected option promoted on replicated simulator menus?

    Each comparison uses the original argmax and an alternative whose
    continuation was better in >=3 of four streams, by >=0.1 on average.
    This is a post-fit diagnostic, with no new action labels for training.
    """
    out = {}
    for actor, scale in [
        ("cold_win", 1),
        ("cold_pulse", 1),
        ("binary", SCALE),
        ("rules", SCALE),
    ]:
        gaps = []
        shifted = []
        changed = 0
        menus = 0
        for _, _, grid, z in items:
            orig = z["parent"] / scale
            top = int(orig.argmax())
            better = [i for i, j in pairs(grid, 0.8) if j == top]
            if not better:
                continue
            menus += 1
            new = z[actor]
            changed += int(new.argmax() in better)
            for i in better:
                gap = float(orig[top] - orig[i])
                gaps.append(gap)
                shifted.append(gap - float(new[top] - new[i]))
        out[actor] = {
            "problem_menus": menus,
            "chosen_alternative": changed,
            "comparisons": len(gaps),
            "narrowed": sum(x > 0 for x in shifted),
            "overtook": sum(x > gap for x, gap in zip(shifted, gaps, strict=True)),
            "median_initial_gap": float(np.median(gaps)) if gaps else None,
            "median_absolute_shift": float(np.median(np.abs(shifted)))
            if gaps
            else None,
        }
    return out


def evidence():
    d = json.loads((ROOT / "probe.json").read_text())
    if d["actors"] != {k: digest(f) for k, f in FILES.items()} or d["inputs"] != [
        digest(ROOT / f"answers{i}.json") for i in range(2)
    ]:
        raise ValueError("stale public-state diagnostics")
    for k in ROLES:
        for arm, src, scale in [("cold", SWEEP, 1), ("soft", SOURCE, SCALE)]:
            if d["training_menus"][k][arm] != training_menus(src, k, scale):
                raise ValueError("changed source summaries")
    items = [
        row for i in range(len(BLOCKS)) for row in records(i, FILES, answer_root=ROOT)
    ]
    d["margins"] = draft_margins(items)
    for arm, count in d["margins"].items():
        if (
            count["problem_menus"]
            != d["branch"]["pooled"]["scores"]["parent"]["missed_top"]
        ):
            raise ValueError("inconsistent menu comparison for " + arm)
    return d


def report():
    check_panel()
    training = {k: validated(k) for k in ARMS}
    for mode in ("cold", "soft"):
        a, b = (training[mode + "_" + k]["training"] for k in ("win", "pulse"))
        if a != b:
            raise ValueError("unpaired PPO samples")
    if (
        training["cold_pulse"]["training"]["draws_sha256"]
        == training["soft_pulse"]["training"]["draws_sha256"]
    ):
        raise ValueError("expected fresh trajectories under exploration")
    d = {
        "training": training,
        "parity": verify_parity(),
        "panel": [PROBE.start, PROBE.stop - 1],
        "binary": digest(ACTOR),
        "calibration": digest(REFERENCE),
        "actors": {},
        "roles": {},
        "probe": evidence(),
    }
    comm = json.loads(Path("results/cover.json").read_text())
    paths = {k: ROOT / ("eval-" + k) for k in ["instinct", *ARMS]}
    rows = {k: {} for k in paths}
    for arm, path in paths.items():
        files = [BASE, BASE] if arm == "instinct" else actor_files(ROOT / arm)
        check(path, files, PROBE, "eval")
        d["actors"][arm] = [digest(p) for p in files]
    for role in ROLES:
        info = d["roles"][role] = {
            "community": comm["roles"][role]["community"],
            "policies": {},
        }
        for arm, path in paths.items():
            records, meta = assess(role, path, PROBE)
            rows[arm][role] = records
            meta.pop("old_score")
            meta.pop("mean_reward")
            meta["tempo"] = tally(path, role, PROBE, records)
            meta["window"] = diagnostic(path, role, records)
            info["policies"][arm] = meta
    d["pairs"] = {
        tag: {
            "from": a,
            "to": b,
            "pooled": cluster(rows[a], rows[b]),
            **{k: high_turnover(rows[a][k], rows[b][k]) for k in ROLES},
        }
        for tag, (a, b) in PAIRS.items()
    }
    d["interaction"] = interaction(rows)
    return d


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
