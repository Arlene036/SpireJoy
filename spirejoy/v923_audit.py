"""Card-blind sensitivity audit of the joint reward on sealed training archives."""

import json
from collections import Counter
from pathlib import Path

from v9_collect import ROLES, ROOT, read
from v923_effect import encounter


def censor(boss, tag):
    """Remove information at scoring time. All later game events are held fixed."""
    changed = []
    for ix, (t, en, shield, event) in boss["events"]:
        if event[0] == tag:
            if tag == "flash":
                event = ["flash", None]
            elif tag == "power":
                event = ["power", event[1], 0, event[3]]
            else:
                raise ValueError("unsupported ablation")
        changed.append((ix, (t, en, shield, event)))
    return {"boss": boss["boss"], "events": changed}


def check(game, table, role, counts):
    if "fork" not in game:
        raise ValueError("expected continuation")
    counts["runs"] += 1
    if not game["won"]:
        return
    counts["wins"] += 1
    if len(game["bosses"]) != 2:
        raise ValueError("incomplete win")
    increased = False
    for boss in game["bosses"].values():
        base, score, facts = encounter(boss, table, role)
        n = facts["peak"]
        counts.update(
            encounters=1,
            with_evidence=int(n > 0),
            beyond_cap=int(n > 2),
            beyond_cap_with_room=int(n > 2 and base < 1),
            saturated_before=int(base == 1),
            encounters_increased=int(score > base),
            observed_multiple_channels=int(len(facts["observed"]) > 1),
        )
        counts["peak_" + str(n)] += 1
        counts.update(facts["observed"])
        increased |= score > base
        if n:
            for tag in ("power", "flash"):
                old, masked, f = encounter(censor(boss, tag), table, role)
                if old != base or masked != base or f["peak"]:
                    raise ValueError("unexpected status dependence")
                counts["checked_without_" + tag] += 1
    counts["wins_increased"] += int(increased)


def audit():
    from v913_run import check_data
    from v921_run import PANELS, check_fresh

    check_data()
    for key in "CD":
        check_fresh(key)
    table = json.loads((ROOT / "calibration.json").read_text())
    report = {}
    for label in ("AB", "CD"):
        report[label] = {}
        for role in ROLES:
            counts = Counter()
            for key in label:
                folder, seeds = PANELS[key]
                for seed in seeds:
                    parent, *branches = read(folder / "train" / f"{role}-{seed}.gz")
                    if "fork" in parent:
                        raise ValueError("expected unbranched parent")
                    for game in branches:
                        check(game, table, role, counts)
            report[label][role] = counts
    return report


if __name__ == "__main__":
    from v921_run import write

    dest = Path("runs/v923")
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "sensitivity.json", audit())
