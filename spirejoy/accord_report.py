"""Complete factorial contrast on new autonomous starts."""

import json
from collections import Counter
from pathlib import Path

from accord_audit import inspect
from accord_fit import validated
from accord_flow import diagnostic
from accord_probe import policies
from accord_trial import DEV, POLICIES, ROOT, actors, validate_split
from cascade_fit import validated as original
from cascade_report import EXTRA, supplement
from cascade_reward import KNOTS
from compass_fit import validated as binary
from match_report import cluster, high_turnover
from pulse_reward import REFERENCE
from replica_probe import BLOCKS
from soft_fit import check
from switch_report import deltas
from tempo_report import AXES, evaluate
from v9_collect import ACTOR, ROLES, digest
from vector_report import games


def first_change(before, after):
    """For equal tower weights / deterministic inference, find the first draft disagreement."""
    out = Counter()
    for a, b in zip(before, after, strict=True):
        for x, y in zip(a["picks"], b["picks"]):
            if x == y:
                continue
            if x[:3] != y[:3] or x[4] != y[4]:
                raise ValueError("states diverged before a different reward choice")
            out["changed"] += 1
            out["act_" + str(x[0])] += 1
            out["to_skip"] += int(y[2][y[3]][0] == 18)
            out["from_skip"] += int(x[2][x[3]][0] == 18)
            break
        else:
            if a != b:
                raise ValueError("changed outside the draft head")
            out["same"] += 1
    return out


def report(data=None):
    validate_split()
    training = {
        "win": binary("win"),
        "cascade": original(),
        "accord": validated(),
        "paired_win": validated("paired_win"),
    }
    if any(d["training"] != training["win"]["training"] for d in training.values()):
        raise ValueError("unpaired training sample")
    probe = json.loads((ROOT / "probe.json").read_text())
    if probe["actors"] != {k: digest(p) for k, p in policies().items()} or probe[
        "inputs"
    ] != [digest(ROOT / f"answers{i}.json") for i in range(len(BLOCKS))]:
        raise ValueError("different probe inputs")
    out = {
        "audit": inspect(data),
        "training": training,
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
            stats["policies"][arm] = meta
    for a, b in [
        ("win", "cascade"),
        ("win", "paired_win"),
        *((k, "accord") for k in POLICIES if k != "accord"),
    ]:
        pair = out["pairs"][b + "_vs_" + a] = {
            "pooled": cluster(rows[a], rows[b]),
            "per_start": deltas(rows[a], rows[b], (*AXES, *EXTRA)),
            **{role: high_turnover(rows[a][role], rows[b][role]) for role in ROLES},
        }
        if out["actors"][a][:2] == out["actors"][b][:2]:
            pair["first_change"] = {
                role: first_change(
                    games(paths[a], role, DEV), games(paths[b], role, DEV)
                )
                for role in ROLES
            }
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
