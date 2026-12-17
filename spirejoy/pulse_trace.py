"""Account for damage outside observed play scopes without modifying rewards."""

import json
from collections import Counter
from copy import deepcopy

from pulse_schedule import ROOT
from v9_collect import ACTOR, CAL, PARENT, ROLES, collect, digest, read, weights
from v9_collect import ROOT as SIM
from v9_score import raw
from video_rules_audit import check_manifest

PROBE = ROOT / "trace"
STARTS = CAL[:16]


def probe(actor=ACTOR, jobs=1):
    collect(PROBE, weights(PARENT), STARTS, "trace-cal", jobs, actor=actor)


def without_extra(game):
    out = deepcopy(game)
    widths = {"hit": 5, "power": 4, "flash": 2}
    for boss in out["bosses"].values():
        for _, (_, _, _, e) in boss["events"]:
            if e[0] in widths:
                if len(e) != widths[e[0]] + 1:
                    raise ValueError("missing telemetry")
                e.pop()
    return out


def account(boss):
    """Split enemy HP loss into disjoint, observable categories."""
    events = boss["events"]
    r = raw(boss, k=max(t for _, (t, *_) in events), detail=True)
    ledger = {i for i, _, _ in r["ledger"]}
    result = Counter()
    for i, (_, _, _, e) in events:
        if e[0] != "hit":
            continue
        n = max(0, e[2] - max(e[3], 0))
        result["total"] += n
        if i in ledger:
            result["traced"] += n
        elif e[4]:
            result["outside"] += n
            result["outside_after_" + events[i - 1][1][3][0]] += n
        else:
            result["unmarked"] += n
    if result["traced"] + result["outside"] + result["unmarked"] != result["total"]:
        raise ValueError("invalid ledger")
    return result


def observations(boss, *, require_player=False, indices=None):
    """Collect status measurements prior to matching amounts.

    A prior application is temporal evidence only. Some effects have no
    applier, and combat can reapply a status after its earlier instance ends.
    """
    out = []
    applied = set()
    stack = []
    for index, (turn, _, _, e) in boss["events"]:
        if e[0] == "play":
            stack.append(e[1])
        elif e[0] == "finish":
            if stack.pop() != e[1]:
                raise ValueError("unbalanced play")
        elif e[0] == "power" and not e[3] and e[2] > 0 and stack:
            target, applier = e[4]
            if target and (
                applier == "self" or (not require_player and applier is None)
            ):
                applied.add((target, e[1]))
        elif e[0] == "hit":
            dealer, amount, status = e[5]
            loss = max(0, e[2] - max(e[3], 0))
            if dealer is not None or not loss or stack:
                continue
            if amount < loss:
                raise ValueError("inconsistent damage")
            candidates = [
                (e[1], kind, uid, n, (e[1], kind) in applied)
                for kind, uid, n in status
                if n >= 2
            ]
            if indices is not None:
                indices.append(index)
            out.append((turn, loss, amount, candidates))
    return out


def identify(rows, shift=0):
    """One exact, unambiguous match, then recurrence under a changed stack.

    A negative control rotates the candidate damage amounts within one fight.
    Each successful packet is counted once, capped by effective damage.
    """
    counts = Counter()
    by_instance = {}
    for i, (t, loss, _, status) in enumerate(rows):
        value = rows[(i + shift) % len(rows)][2]
        match = [a for a in status if a[3] == value]
        if len(match) != 1:
            continue
        target, kind, uid, n, prior = match[0]
        counts["unique"] += loss
        if not prior:
            continue
        counts["prior"] += loss
        by_instance.setdefault((target, kind, uid), []).append((t, n, loss))
    for matches in by_instance.values():
        if any(t != u and n != m for t, n, _ in matches for u, m, _ in matches):
            counts["recurrent"] += sum(loss for _, _, loss in matches)
    return counts


def audit():
    base = SIM / "cal"
    reference = check_manifest(base, "cal", CAL)
    trial = check_manifest(PROBE, "trace-cal", STARTS)
    if trial[1:] != reference[1:] or trial[1:] != [digest(f) for f in weights(PARENT)]:
        raise ValueError("changed policy")
    report = {
        "probe_manifest": trial,
        "calibration": reference,
        "probe_starts_per_role": len(STARTS),
        "roles": {},
    }
    for role in ROLES:
        full, sub, control = Counter(), Counter(), Counter()
        for s in CAL:
            key = f"{role}-{s}.gz"
            (original,) = read(base / key)
            if s in STARTS:
                (observed,) = read(PROBE / key)
                if without_extra(observed) != original:
                    raise ValueError("replay drift")
                sub["matched"] += 1
            if not original["won"]:
                continue
            full["wins"] += 1
            for boss in original["bosses"].values():
                full.update(account(boss))
            if s not in STARTS:
                continue
            sub["wins"] += 1
            seen = False
            for boss in observed["bosses"].values():
                sub.update(account(boss))
                rows = observations(boss)
                sub["eligible"] += sum(row[1] for row in rows)
                hits = identify(rows)
                sub.update(hits)
                sub["recurrent_explicit_player"] += identify(
                    observations(boss, require_player=True)
                )["recurrent"]
                sub["fights_with_matches"] += int(hits["recurrent"] > 0)
                seen |= hits["recurrent"] > 0
                # Average across all nonzero cyclic shifts within this encounter.
                if len(rows) > 1:
                    for shift in range(1, len(rows)):
                        control.update(
                            {
                                k: v / (len(rows) - 1)
                                for k, v in identify(rows, shift).items()
                            }
                        )
                else:
                    # A singleton can never provide recurring evidence.
                    control.update(identify(rows))
            sub["wins_with_matches"] += int(seen)
        report["roles"][role] = {
            "calibration": dict(full),
            "probe": dict(sub),
            "rotated_mean": dict(control),
        }
    return report


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("probe", "audit"))
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    if args.action == "probe":
        probe(jobs=args.jobs)
    else:
        print(json.dumps(audit(), indent=2, allow_nan=False))
