"""Report fresh greedy A10 trajectories, fixed menu tests and independent rollouts."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from delta_collect import DEV, ROOT
from delta_confirm import changed, summarize
from delta_data import returns
from delta_fit import LABELS, validate
from delta_trial import POLICIES, verify
from delta_views import files
from horizon_report import measure, paired, paired_mean, public_training
from pulse_reward import Pulse
from v9_collect import ROLES, digest
from v9_score import raw
from vector_report import games


def follow_through(boss):
    """Fraction of damage from direct manual plays after a first damaging play.

    Multi-hit packets within one play count together. Use source start order.
    """
    events = boss["events"]
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    damage = defaultdict(lambda: defaultdict(int))
    total = 0
    end = {}
    for i, (t, _, _, e) in events:
        if e[0] == "enemy":
            end.setdefault(t, i)
        if e[0] == "hit":
            total += max(0, e[2] - max(0, e[3]))
    # Only use play scopes and hits before the first observed enemy action.
    for i, p, n in graph["ledger"]:
        t, _, _, e = events[i][1]
        pt, _, _, play = events[p][1]
        if (
            e[0] == "hit"
            and n > 0
            and t == pt
            and t > 0
            and not play[3]
            and i < end.get(t, len(events))
        ):
            damage[t][p] += n
    later = sum(sum(d.values()) - d[min(d)] for d in damage.values())
    if not 0 <= later <= total:
        raise ValueError("inconsistent hit accounting")
    return later / total if total else 0.0


def metrics(runs):
    data = [[follow_through(b) for b in g["bosses"].values()] for g in runs if g["won"]]
    if not all(len(d) == 2 for d in data):
        raise ValueError("missing boss")
    return {
        "both": sum(all(d) for d in data),
        "per_win": fmean(map(fmean, data)),
        "per_start": sum(map(fmean, data)) / len(runs),
    }


def measure_policy(folder, role, openings):
    runs = list(games(folder, role, openings))
    rows, meta = measure(role, runs, extended=True)
    meta["follow_through"] = metrics(runs)
    reward = returns([[x["win"], x["pulse"], x["finale"]] for x in rows], False)
    meta["per_start"]["rule_return"] = float(reward.mean())
    meta["means_won"]["rule_return"] = float(reward.sum() / meta["wins"])
    for row, value in zip(rows, reward, strict=True):
        row["rule_return"] = float(value)
    return rows, meta


def report():
    training = {k: validate(k) for k in LABELS}
    if any(d["training"] != training["delta"]["training"] for d in training.values()):
        raise ValueError("mismatched samples")
    if (
        training["joint"]["updates"] != training["delta"]["updates"]
        or training["joint"]["config"] != training["delta"]["config"]
    ):
        raise ValueError("different PPO base")
    fixed = json.loads((ROOT / "choices.json").read_text())
    audit = json.loads((ROOT / "audit.json").read_text())
    modified = changed()
    check = summarize(sorted({x["seed"] for x in modified}), modified)
    if check != json.loads((ROOT / "confirmation.json").read_text()):
        raise ValueError("mismatched confirmation report")
    expected = {k: digest(p) for k, p in files().items()}
    if fixed["weights"] != expected or audit["weights"] != {
        ("delta" if k == "rules" else k): v for k, v in expected.items()
    }:
        raise ValueError("different policies in diagnostic runs")
    roles = {}
    actors = {}
    all_rows = {}
    ref = json.loads(Path("results/horizon.json").read_text())
    for label in POLICIES:
        folder, params = verify(label)
        actors[label] = list(map(digest, params))
        all_rows[label] = {}
        for role in ROLES:
            cohort = roles.setdefault(
                role,
                {
                    "policies": {},
                    "cut": Pulse(role).reference["cut"],
                    "community": ref["roles"][role]["community"],
                },
            )
            rows, meta = measure_policy(folder, role, DEV)
            all_rows[label][role] = rows
            cohort["policies"][label] = meta
    if actors["instinct"] != ref["actors"]["instinct"]:
        raise ValueError("different reference actor")
    comparisons = {
        f"delta_vs_{k}": paired(all_rows[k], all_rows["delta"])
        for k in POLICIES
        if k != "delta"
    }
    for key, stats in comparisons.items():
        other = all_rows[key.removeprefix("delta_vs_")]
        stats["rule_return"] = paired_mean(other, all_rows["delta"], "rule_return")
    return {
        "dev": [DEV.start, DEV.stop - 1],
        "training": public_training(training),
        "actors": actors,
        "roles": roles,
        "paired": comparisons,
        "fixed": fixed,
        "audit": audit,
        "confirmation": check,
    }


if __name__ == "__main__":
    (ROOT / "report.json").write_text(
        json.dumps(report(), indent=2, allow_nan=False) + "\n"
    )
