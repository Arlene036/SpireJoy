"""Paired delayed-output diagnostics. The scorer and models never read telemetry."""

import argparse
import json
from collections import Counter

from orbit_trial import DEV, ROOT, actors, validate_split
from pulse_reward import Pulse
from pulse_trace import account, identify, observations, without_extra
from soft_fit import check
from v9_collect import ROLES, collect, digest, read

ARMS = ("orbit_win", "orbit")
SUBSET = DEV[:16]


def isolated(events, lethal, shift=0):
    """Single matching packet on an instance. Never count it as recurrence too."""
    if len(events) != len(lethal):
        raise ValueError("packet alignment")
    instances = {}
    for i, (_, loss, _, candidates) in enumerate(events):
        amount = events[(i + shift) % len(events)][2]
        match = [c for c in candidates if c[3] == amount]
        if len(match) != 1 or not match[0][-1]:
            continue
        key = match[0][:3]
        instances.setdefault(key, []).append((loss, lethal[i]))
    singles = [
        hits[0][0] for hits in instances.values() if len(hits) == 1 and hits[0][1]
    ]
    return Counter(isolated_loss=sum(singles), isolated_count=len(singles))


def measure(boss):
    stats = account(boss)
    indices = []
    events = observations(boss, indices=indices)
    lethal = [boss["events"][i][1][3][3] <= 0 for i in indices]
    singles = isolated(events, lethal)
    stats.update(singles)
    if len(events) > 1:
        stats["testable_loss"] = singles["isolated_loss"]
        stats["isolated_rotated"] = sum(
            isolated(events, lethal, i)["isolated_loss"] for i in range(1, len(events))
        ) / (len(events) - 1)
    else:
        stats["singleton_loss"] = singles["isolated_loss"]
    stats.update(identify(events))
    stats["eligible"] = sum(e[1] for e in events)
    stats["explicit"] = identify(observations(boss, require_player=True))["recurrent"]
    stats["rotated"] = sum(
        identify(events, i)["recurrent"] for i in range(1, len(events))
    ) / max(len(events) - 1, 1)
    if stats["recurrent"] + stats["isolated_loss"] > stats["prior"]:
        raise ValueError("duplicated packet")
    if not (
        0
        <= stats["explicit"]
        <= stats["recurrent"]
        <= stats["prior"]
        <= stats["unique"]
        <= stats["eligible"]
        <= stats["unmarked"]
    ):
        raise ValueError("inconsistent delayed-event attribution")
    return stats


def audit(label):
    files = actors(label)
    folder = ROOT / ("trace-" + label)
    base = ROOT / ("eval-" + label)
    check(folder, files, SUBSET, "trace-eval")
    check(base, files, DEV, "eval")
    result = {"actors": [digest(f) for f in files], "roles": {}}
    for role in ROLES:
        rule = Pulse(role)
        counts = Counter()
        for s in SUBSET:
            filename = f"{role}-{s}.gz"
            (g,) = read(folder / filename)
            (ref,) = read(base / filename)
            if without_extra(g) != ref:
                raise ValueError("telemetry changed replay")
            counts["replayed"] += 1
            if not g["won"]:
                continue
            seen = False
            high = rule.target(ref) >= rule.reference["cut"]
            for boss in g["bosses"].values():
                m = measure(boss)
                counts.update(m)
                seen |= m["recurrent"] > 0
            counts.update(
                wins=1,
                high=int(high),
                matched=int(seen),
                matched_high=int(seen and high),
            )
        result["roles"][role] = counts
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=(*ARMS, "audit"))
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    validate_split()
    if args.label == "audit":
        out = {"per_role": len(SUBSET), "arms": {k: audit(k) for k in ARMS}}
        (ROOT / "trace.json").write_text(
            json.dumps(out, indent=2, allow_nan=False) + "\n"
        )
    else:
        files = actors(args.label)
        collect(
            ROOT / ("trace-" + args.label),
            files[:2],
            SUBSET,
            "trace-eval",
            args.jobs,
            draft=files[2],
        )
