"""Count repeat use only when both plays settle and a different play draws the return."""

from collections import Counter
from pathlib import Path

from v9_score import DIMS, raw, score
from v923_effect import evidence
from v924_curve import smooth
from v927_blend import blend
from v931_chain import connected_ids

OUT = Path("runs/v934")


def productive_plays(events, trace):
    """Walk backward from paid outcomes without crossing a turn boundary."""
    paid = set()
    pending = [
        node
        for outcome, node, amount in trace["ledger"]
        if amount > 0 and events[outcome][1][0] == events[node][1][0] > 0
    ]
    while pending:
        i = pending.pop()
        if i in paid:
            continue
        paid.add(i)
        pending.extend(
            parent
            for parent in trace["parents"][i]
            if events[parent][1][0] == events[i][1][0]
        )
    return paid


def returns(boss, trace):
    """Return play indices. Card and character labels never enter the criterion."""
    events, nodes = boss["events"], trace["nodes"]
    paid = productive_plays(events, trace)
    prior, redrawn, result = {}, {}, set()
    for i, (turn, _, _, event) in events:
        tag = event[0]
        if tag in ("gen", "burn"):
            prior.pop(event[1], None)
            redrawn.pop(event[1], None)
        elif tag == "draw":
            uid = event[1]
            redrawn[uid] = prior.get(uid, turn) < turn and not event[3]
        elif tag == "play":
            uid = nodes[i]
            extra = redrawn.pop(uid, False)
            if i not in paid:
                continue
            # A later turn ensures the first recorded payoff has settled.
            prior.setdefault(uid, turn)
            if not extra:
                continue
            arrival = trace["arrivals"][i]
            if not arrival:
                continue
            at, kind, source = arrival
            if (
                at == turn
                and kind == "extra"
                and source in trace["parents"][i]
                and nodes[source] != uid
                and events[source][1][0] == turn
            ):
                result.add(i)
    return result


def measure(game, table, role, counts=None):
    """The same-turn and return criteria share one per-turn cap."""
    counts = Counter() if counts is None else counts
    counts["runs"] += 1
    if not game["won"]:
        return 0.0, 0.0
    if len(game["bosses"]) != 2:
        raise ValueError("both boss scores required")
    before = after = 0.0
    for boss in game["bosses"].values():
        trace = raw(boss, k=None, detail=True)
        dims = score([trace], table, role)["best"]
        base = smooth(blend([dims[k] for k in DIMS]), evidence(boss, trace)["peak"])
        chain = connected_ids(boss, trace)
        plays = returns(boss, trace)
        repeat = {boss["events"][i][1][0] for i in plays}
        active = chain | repeat
        t = max(1, trace["turns"])
        if active and (min(active) < 1 or max(active) > t):
            raise ValueError("invalid active turn")
        a, expanded = [
            0.75 * base + 0.25 * min(1.0, 4 * (len(turns) / t))
            for turns in (chain, active)
        ]
        # The full union alone saturates frequently in the training archive.
        b = (a + expanded) / 2
        counts.update(
            encounters=1,
            turns=t,
            connected_turns=len(chain),
            return_plays=len(plays),
            return_turns=len(repeat),
            return_only_turns=len(repeat - chain),
            active_turns=len(active),
            with_return=int(bool(repeat)),
            raised=int(b > a),
            at_cap=int(4 * len(chain) >= t),
            union_cap=int(4 * len(active) >= t),
        )
        group = "short" if t <= 4 else "medium" if t <= 8 else "long"
        counts[group + "_encounters"] += 1
        counts[group + "_raised"] += int(b > a)
        before += a / 2
        after += b / 2
    counts.update(wins=1, score_chain_sum=before, score_reuse_sum=after)
    return before, after
