"""Matched starts with fixed endpoints separate from training utility."""

import json
from collections import Counter
from pathlib import Path

from accord_fit import validated as prior
from accord_flow import diagnostic
from cascade_report import EXTRA, supplement
from cascade_reward import KNOTS
from match_report import cluster, high_turnover
from pulse_reward import REFERENCE
from replica_probe import BLOCKS
from reprise_audit import audit
from reprise_fit import validated
from reprise_probe import policies
from reprise_reward import KNOTS as NEW_KNOTS
from reprise_reward import Reprise, observe
from reprise_trial import DEV, POLICIES, ROOT, actors, validate_split
from soft_fit import check
from switch_report import deltas
from switch_reward import normalize
from tempo_report import AXES, evaluate
from v9_collect import ACTOR, ROLES, digest
from vector_report import games

NEW = (
    "reprise_index",
    "reprise_quality",
    "reprise_return",
    "any_repeat",
    "late_repeat",
    "both_repeat",
    "both_roles",
)


def recurrences(path, role, rows, meta, *, starts=DEV):
    rule = Reprise(role)
    counts = Counter()
    for game, r in zip(games(path, role, starts), rows, strict=True):
        if "fork" in game:
            raise ValueError("forced action in evaluation")
        score, stats = observe(game)
        v = normalize(score, rule.q)
        j = rule.target(game)
        if abs(j - 0.5 * (r["cascade_max"] + v)) > 1e-8 or not 0 <= j <= r["win"]:
            raise ValueError("reward mismatch")
        counts.update(stats)
        f = Counter(stats)
        r.update(
            reprise_index=v,
            reprise_quality=j,
            reprise_return=0.2 * r["win"] + 0.8 * j,
            any_repeat=int(v > 0),
            late_repeat=int(f["late"] > 0),
            both_repeat=int(f["recurring"] == 2),
            both_roles=int(f["repeated_sources"] > 0 and f["repeated_payoffs"] > 0),
        )
        counts.update(
            high_repeat=int(v > 0 and r["high"]),
            high_no_repeat=int(v == 0 and r["high"]),
        )
    meta["repeat_counts"] = counts
    for k in NEW:
        total = sum(r[k] for r in rows)
        meta["per_start"][k] = total / len(rows)
        if meta["wins"]:
            meta["win_means"][k] = total / meta["wins"]


def report():
    validate_split()
    training = {
        "paired_win": prior("paired_win"),
        "accord": prior(),
        "reprise": validated(),
    }
    if any(
        d["training"] != training["paired_win"]["training"] for d in training.values()
    ):
        raise ValueError("unpaired training sample")
    probe = json.loads((ROOT / "probe.json").read_text())
    if probe["actors"] != {k: digest(p) for k, p in policies().items()} or probe[
        "inputs"
    ] != [digest(ROOT / f"answers{i}.json") for i in range(len(BLOCKS))]:
        raise ValueError("different probe inputs")
    out = {
        "reprise": digest(NEW_KNOTS),
        "training": training,
        "audit": audit(),
        "panel": [DEV.start, DEV.stop - 1],
        "collector": digest(ACTOR),
        "calibration": digest(REFERENCE),
        "cascade": digest(KNOTS),
        "actors": {},
        "roles": {},
        "probe": probe,
        "pairs": {},
    }
    community = json.loads(Path("results/cover.json").read_text())
    rows = {k: {} for k in POLICIES}
    paths = {k: ROOT / ("eval-" + k) for k in POLICIES}
    for arm, path in paths.items():
        files = actors(arm)
        check(path, files, DEV, "eval")
        out["actors"][arm] = [digest(p) for p in files]
        for role in ROLES:
            stats = out["roles"].setdefault(
                role,
                {"community": community["roles"][role]["community"], "policies": {}},
            )
            rows[arm][role], meta = evaluate(role, path, starts=DEV)
            supplement(role, path, rows[arm][role], meta, starts=DEV)
            meta["support"] = diagnostic(games(path, role, DEV), rows[arm][role])
            recurrences(path, role, rows[arm][role], meta)
            stats["policies"][arm] = meta
    for a, b in [
        ("paired_win", "accord"),
        *((k, "reprise") for k in POLICIES if k != "reprise"),
    ]:
        out["pairs"][b + "_vs_" + a] = {
            "pooled": cluster(rows[a], rows[b]),
            "per_start": deltas(rows[a], rows[b], (*AXES, *EXTRA, *NEW)),
            **{role: high_turnover(rows[a][role], rows[b][role]) for role in ROLES},
        }
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
