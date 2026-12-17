"""Matched tests of expanded coverage and terminal utility, including interaction."""

import json
from pathlib import Path

import numpy as np

from accord_fit import validated as prior
from accord_flow import diagnostic
from cascade_report import EXTRA, supplement
from cascade_reward import KNOTS
from match_report import cluster, high_turnover
from orbit_fit import validated
from orbit_probe import policies
from orbit_trial import DEV, POLICIES, ROOT, actors, validate_split
from pulse_reward import REFERENCE
from replica_probe import BLOCKS
from reprise_drivers import audit
from reprise_fit import validated as previous
from reprise_report import NEW, recurrences
from reprise_reward import KNOTS as NEW_KNOTS
from soft_fit import check
from switch_report import deltas
from tempo_report import AXES, evaluate
from v9_collect import ACTOR, ROLES, digest
from vector_report import games


def interaction(rows):
    """Subtract the old reward contrast from the new one. Pair all four by index."""
    order = ("orbit", "orbit_win", "reprise", "paired_win")
    x = np.array(
        [
            [[[r["win"], r["high"]] for r in rows[k][role]] for role in ROLES]
            for k in order
        ],
        dtype=float,
    ).sum(1)
    n = x.shape[1]
    idx = np.random.default_rng(96544).integers(n, size=(5000, n))

    def effect(totals):
        w, h = totals.T
        return np.array(
            [
                w / (n * len(ROLES)),
                h / (n * len(ROLES)),
                np.divide(h, w, out=np.full_like(h, np.nan), where=w > 0),
            ]
        ) @ [1, -1, -1, 1]

    value = effect(x.sum(1))
    boot = effect(x[:, idx].sum(2))
    out = {}
    for key, v, b in zip(("win", "high", "conditional"), value, boot, strict=True):
        good = b[np.isfinite(b)]
        if not len(good) or not np.isfinite(v):
            raise ValueError("undefined win fraction")
        out[key] = {
            "mean": float(v),
            "valid": len(good),
            "interval": np.quantile(good, [0.025, 0.975]).tolist(),
        }
    return out


def replication(current):
    """Only combine non-overlapping measurements of identical fixed policies."""
    path = Path("results/reprise.json")
    old = json.loads(path.read_text())
    if old["panel"][1] >= current["panel"][0] or any(
        old[k] != current[k] for k in ("collector", "calibration", "cascade", "reprise")
    ):
        raise ValueError("not independent panels under the same scorer")
    combined = {}
    for arm in ("instinct", "paired_win", "reprise"):
        if old["actors"][arm] != current["actors"][arm]:
            raise ValueError("different checkpoint in old comparison")
        combined[arm] = {
            name: sum(
                d["roles"][k]["policies"][arm][name]
                for k in ROLES
                for d in (old, current)
            )
            for name in ("starts", "wins", "proxy_high")
        }
    return {"reference": digest(path), "combined": combined}


def report():
    validate_split()
    training = {
        "paired_win": prior("paired_win"),
        "reprise": previous(),
        "orbit_win": validated("orbit_win"),
        "orbit": validated(),
    }
    for rules, binary in (("orbit", "orbit_win"), ("reprise", "paired_win")):
        if training[rules]["training"] != training[binary]["training"]:
            raise ValueError("unpaired training sample")
    probe = json.loads((ROOT / "probe.json").read_text())
    if probe["actors"] != {k: digest(p) for k, p in policies().items()} or probe[
        "inputs"
    ] != [digest(ROOT / f"answers{i}.json") for i in range(len(BLOCKS))]:
        raise ValueError("different probe inputs")
    transfer = json.loads((ROOT / "transfer.json").read_text())
    if transfer["actors"] != probe["actors"] or any(
        entry["menus"] != probe["test"][role]["n"]
        or entry["changed"]
        != probe["test"][role]["contrast"]["rules_vs_" + label]["counts"].get(
            "changed", 0
        )
        for role in ROLES
        for label, entry in transfer["roles"][role].items()
    ):
        raise ValueError("different out-of-training actions")
    evidence = json.loads((ROOT / "evidence.json").read_text())
    if (
        evidence["sample_sha256"] != training["orbit"]["training"]["sample_sha256"]
        or evidence["screens"] != digest(ROOT / "screens.json")
        or evidence["actors"]
        != {label: digest(actors(label)[-1]) for label in POLICIES}
    ):
        raise ValueError("mismatched fork audit")
    out = {
        "reprise": digest(NEW_KNOTS),
        "training": training,
        "evidence": evidence,
        "transfer": transfer,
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
    for arm in POLICIES:
        path = ROOT / ("eval-" + arm)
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
            recurrences(path, role, rows[arm][role], meta, starts=DEV)
            stats["policies"][arm] = meta
    for a, b in [
        ("paired_win", "reprise"),
        ("paired_win", "orbit_win"),
        *((k, "orbit") for k in POLICIES if k != "orbit"),
    ]:
        out["pairs"][b + "_vs_" + a] = {
            "pooled": cluster(rows[a], rows[b]),
            "per_start": deltas(rows[a], rows[b], (*AXES, *EXTRA, *NEW)),
            **{role: high_turnover(rows[a][role], rows[b][role]) for role in ROLES},
        }
    out["interaction"] = interaction(rows)
    out["replication"] = replication(out)
    return out


if __name__ == "__main__":
    path = ROOT / "report.json"
    path.write_text(json.dumps(report(), indent=2, allow_nan=False) + "\n")
    drivers = audit(
        path,
        root=ROOT,
        starts=DEV,
        labels=POLICIES,
        actor_fn=actors,
        control="orbit_win",
    )
    (ROOT / "drivers.json").write_text(
        json.dumps(drivers, indent=2, allow_nan=False) + "\n"
    )
