"""Compare joint and exclusive wins separately, after the primary analysis."""

import json
from collections import Counter
from statistics import mean

import recur_trial
from joyrm.reuse import ReuseRewardModel
from v9_collect import ROLES, digest, read


def matched_summary(pairs):
    """Descriptive joint wins. Keep exclusive wins separate from quality changes."""
    kept = []
    counts = Counter()
    high = {"binary": Counter(), "recur": Counter()}
    for a, b in pairs:
        for label, row in zip(("binary", "recur"), (a, b), strict=True):
            if row["won"] and row["joy"] >= 0.7:
                high[label][row["credited"]] += 1
        if a["won"] and b["won"]:
            kept.append((a, b))
            counts["lost_high"] += a["joy"] >= 0.7 > b["joy"]
            counts["gained_high"] += b["joy"] >= 0.7 > a["joy"]
            counts["both_high"] += min(a["joy"], b["joy"]) >= 0.7
        else:
            counts["binary_high_exclusive"] += a["won"] and a["joy"] >= 0.7
            counts["recur_high_exclusive"] += b["won"] and b["joy"] >= 0.7
    return {
        "wins": len(kept),
        "high_by_family": high,
        "changes": counts,
        "mean_difference": {
            k: mean(b[k] - a[k] for a, b in kept) if kept else None
            for k in ("size", "build", "realized", "combat", "joy")
        },
    }


def common(trial):
    model = ReuseRewardModel()
    folders = [trial.verify(label)[0] for label in ("binary", "recur")]

    def one(folder, role, start):
        (game,) = read(folder / f"{role}-{start}.gz")
        return {**model.evaluate(game), "won": game["won"], "size": len(game["deck"])}

    return {
        role: matched_summary(
            [one(folder, role, i) for folder in folders] for i in trial.DEV
        )
        for role in ROLES
    }


def main():
    report = recur_trial.ROOT / "report.json"
    data = json.loads(report.read_text())
    for tag in ("binary", "recur"):
        _, actor = recur_trial.verify(tag)
        if data["actors"][tag] != [digest(p) for p in actor]:
            raise ValueError("actor mismatch")
    paired = common(recur_trial)
    for role, row in paired.items():
        shifts = row["changes"]
        for tag, delta in (("binary", "lost_high"), ("recur", "gained_high")):
            n = data["roles"][role]["policies"][tag]["reward_model"]["at_least_07"]
            if n != sum(row["high_by_family"][tag].values()) or n != (
                shifts["both_high"] + shifts[delta] + shifts[tag + "_high_exclusive"]
            ):
                raise ValueError("incorrect high count")
    (recur_trial.ROOT / "common.json").write_text(
        json.dumps(
            {"primary_sha256": digest(report), "roles": paired},
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
