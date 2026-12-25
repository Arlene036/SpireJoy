"""Held-out diagnostics only. Never feed these indicators to a policy or scorer."""

from collections import Counter

from g14_cycle import cycle


def audit(game):
    report = Counter()
    for b in game["bosses"].values():
        row = cycle(b)
        report.update(row)
        if b["room"] == "boss":
            report.update({"boss_" + k: v for k, v in row.items()})
        if row["compressed"] and row["replay_after_compression"]:
            report["cycle_runs"] = 1
    return report
