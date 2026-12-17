"""Matched natural games and an independent event audit. No training imports this file."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from compass_curve import run as response_curve
from compass_fit import check_pairs
from compass_probe import policies
from compass_trial import DEV, POLICIES, ROOT, actors, validate_split
from match_report import cluster, high_turnover
from pulse_reward import REFERENCE
from replica_probe import BLOCKS
from soft_fit import check
from switch_report import deltas
from switch_window import autoplay
from tempo_report import AXES, evaluate
from tempo_reward import KNOTS
from v9_collect import ACTOR, ROLES, digest
from v9_score import raw
from vector_report import games


def recycling(boss):
    """Check temporal order, matching an instance across two distinct play scopes.

    Require a fresh draw after an in-scope burn of a different card. Only
    player hits with nonzero effective damage qualify. No credit for two hits
    of the same play, a free repeat with no draw, or another copy.
    """
    events = boss["events"]
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    landed = {
        i: p for i, p, v in graph["ledger"] if events[i][1][3][0] == "hit" and v > 0
    }
    out = Counter()
    active = []
    previous = {}
    fresh = {}
    burn = -1
    used = set()
    for i, (turn, _, _, e) in events:
        tag = e[0]
        uid = (
            e[1]
            if tag in ("play", "finish", "draw", "burn", "discard", "gen")
            else None
        )
        if tag == "play":
            active.append((uid, i, fresh.pop(uid, None)))
        elif tag == "finish":
            for j in range(len(active) - 1, -1, -1):
                if active[j][0] == uid:
                    active.pop(j)
                    break
        elif tag == "burn" and active and active[-1][0] != uid:
            burn = i
            out["other_burns"] += 1
        if tag in ("burn", "discard", "gen"):
            fresh.pop(uid, None)
        if tag == "draw":
            fresh[uid] = (i, not e[3], burn)
        if i not in landed or landed[i] in used:
            continue
        u, scope, arrival = active[-1]
        if scope != landed[i]:
            raise ValueError("resolution ledger mismatch")
        used.add(scope)
        if u in previous and arrival:
            first, prior_turn = previous[u]
            draw, extra, before = arrival
            out["redrawn_hits"] += 1
            if first < before < draw:
                out["after_burn"] += 1
                if extra:
                    out["extra_after_burn"] += 1
                    if prior_turn == turn:
                        out["one_turn"] += 1
        previous[u] = i, turn
    return out


def incidence(run):
    total = Counter()
    if run["won"]:
        for b in run["bosses"].values():
            total.update(recycling(b))
            total.update(autoplay(b, within_turn=True))
    return +total


def interaction(rows):
    """Paired factorial interaction, with one bootstrap index per opening."""
    keys = ("win", "high", "J", "engine")
    arr = np.asarray(
        [
            [[[r[k] for k in keys] for r in rows[a][role]] for role in ROLES]
            for a in ("weak_rules", "weak_win", "rules", "win")
        ],
        float,
    ).mean(1)
    n = arr.shape[1]
    idx = np.random.default_rng(96544).integers(n, size=(5000, n))
    means = np.concatenate(
        [arr.mean(axis=1, keepdims=True), arr[:, idx, :].mean(axis=2)], 1
    )
    ok = (means[:, :, 0] > 0).all(axis=0)
    if not ok[0]:
        raise ValueError("conditional rate undefined")
    frac = means[:, ok, 1] / means[:, ok, 0]
    out = {}
    for name, m in [
        *((key, means[:, :, i]) for i, key in enumerate(keys)),
        ("conditional", frac),
    ]:
        delta = (m[0] - m[1]) - (m[2] - m[3])
        out[name] = {
            "mean": float(delta[0]),
            "interval": np.quantile(delta[1:], [0.025, 0.975]).tolist(),
            "valid": len(delta) - 1,
        }
    return out


def report():
    validate_split()
    training = check_pairs()
    probe = json.loads((ROOT / "probe.json").read_text())
    if probe["actors"] != {k: digest(p) for k, p in policies().items()} or probe[
        "inputs"
    ] != [digest(ROOT / f"answers{i}.json") for i in range(len(BLOCKS))]:
        raise ValueError("different probe inputs")
    evidence = json.loads((ROOT / "evidence.json").read_text())
    if evidence["replay"] != training["win"]["training"]["sample_sha256"] or evidence[
        "hashes"
    ] != {a: m["actors"][2] for a, m in training.items()}:
        raise ValueError("unmatched training menu evidence")
    out = {
        "evidence": evidence,
        "response_curve": response_curve(),
        "training": training,
        "panel": [DEV.start, DEV.stop - 1],
        "collector": digest(ACTOR),
        "calibration": digest(REFERENCE),
        "tempo": digest(KNOTS),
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
            counts = Counter()
            occurrences = Counter()
            for g in games(path, role, DEV):
                events = incidence(g)
                counts.update(events)
                occurrences.update(events.keys())
            meta["recycling"] = {"wins": dict(occurrences), "events": dict(counts)}
            stats["policies"][arm] = meta
    for a, b in [
        ("win", "rules"),
        ("win", "weak_win"),
        ("instinct", "rules"),
        ("tempo", "rules"),
        *((k, "weak_rules") for k in POLICIES if k != "weak_rules"),
    ]:
        out["pairs"][b + "_vs_" + a] = {
            "pooled": cluster(rows[a], rows[b]),
            "per_start": deltas(rows[a], rows[b], AXES),
            **{role: high_turnover(rows[a][role], rows[b][role]) for role in ROLES},
        }
    out["interaction"] = interaction(rows)
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
