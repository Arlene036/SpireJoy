"""Deterministic, name-blind payoff profiles for offline A10 reward experiments.

The caller supplies complete terminal V9 runs. No human demonstrations, community
frequencies, player HP, deck composition, policy weights or fitted parameters.
"""

from collections import Counter, defaultdict
from math import prod, sqrt

from v9_score import raw, reward

AXES = ("burst", "chain", "return")


def recurrence(uses):
    """Strongest short cycle for one instance. Distinct paid plays only.

    The share assigned to one dominant use cannot exceed all its partners.
    Ordering is play order, and the next use must arrive via a fresh draw
    after a previous payout. A single downstream hit cannot prove a loop.
    """
    best = 0
    for group in uses.values():
        total = peak = 0
        last_turn = paid_at = -1
        for turn, draw_at, first, last, amount in group:
            if turn - last_turn > 2 or draw_at <= paid_at or first <= paid_at:
                total = peak = 0
            total += amount
            peak = max(peak, amount)
            best = max(best, min(total, 2 * (total - peak)))
            last_turn, paid_at = turn, last
    return best


def encounter(boss):
    """Trace each realized damage packet back through transfers, once per route."""
    events = boss["events"]
    # Use the full fight. Preserve the original eight-turn V9 control unmodified.
    last = max((event[0] for _, event in events), default=0)
    trace = raw(boss, k=last, detail=True)
    nodes, parents = trace["nodes"], trace["parents"]
    if not trace["turns"]:
        raise ValueError("no combat rounds")
    draws, redrawn = {}, {}
    damage, largest, unknown = Counter(), Counter(), Counter()
    all_largest = Counter()
    for i, (turn, _, _, e) in events:
        tag = e[0]
        if tag == "draw":
            draws[e[1]] = i
        elif tag == "play":
            redrawn[i] = draws.pop(e[1], -1)
        elif tag in ("gen", "burn"):
            draws.pop(e[1], None)
        elif tag == "hit":
            n = max(0, e[2] - max(0, e[3]))
            if e[4]:
                damage[turn] += n
                largest[turn] = max(largest[turn], n)
            else:
                unknown[turn] += n
            all_largest[turn] = max(all_largest[turn], n)

    total = damage.total() + unknown.total()
    if total <= 0:
        raise ValueError("no effective monster HP loss")
    linked_by_turn = Counter()
    traced = linked_block = 0
    by_play = defaultdict(list)
    for event, node, amount in trace["ledger"]:
        # Group by *instance*, retaining its latest occurrence in this path.
        # A diamond of parents or a multihit cannot create fictitious replays.
        todo, visited, latest = [node], set(), {}
        while todo:
            j = todo.pop()
            if j in visited:
                continue
            visited.add(j)
            uid = nodes[j]
            latest[uid] = max(j, latest.get(uid, -1))
            todo.extend(parents[j])
        if events[event][1][3][0] == "incoming":
            linked_block += amount * (len(latest) > 1)
            continue
        traced += amount
        if len(latest) > 1:
            linked_by_turn[events[event][1][0]] += amount
        for play in latest.values():
            by_play[play].append((event, amount))

    uses = defaultdict(list)
    for play, hits in sorted(by_play.items()):
        uses[nodes[play]].append(
            (
                events[play][1][0],
                redrawn[play],
                hits[0][0],
                hits[-1][0],
                sum(n for _, n in hits),
            )
        )
    linked = linked_by_turn.total()
    early = linked_by_turn[1] + linked_by_turn[2]
    sustained = 2 * max(
        (min(amount, linked_by_turn[t + 1]) for t, amount in linked_by_turn.items()),
        default=0,
    )
    repeated = recurrence(uses)
    if not 0 <= max(linked, repeated) <= traced <= damage.total():
        raise ValueError("duplicate or misattributed damage")

    def burst(turns, singles):
        return sqrt(
            max((0.7 * n + 0.3 * singles[t] for t, n in turns.items()), default=0)
            / total
        )

    return {
        "burst": burst(damage, largest),
        "chain": sqrt(linked / total),
        "opening": sqrt(early / total),
        "sustain": sqrt(sustained / total),
        "return": sqrt(repeated / total),
        # Sensitivity only. No extra credit for unattributed events by default.
        "inclusive_burst": burst(damage + unknown, all_largest),
        "total": total,
        "unattributed": unknown.total(),
        "traced": traced,
        "linked": linked,
        "repeated": repeated,
        "linked_block": linked_block,
        "turns": trace["turns"],
    }


def profile(fights, *, inclusive=False):
    """Peak plus evidence for the same experience in both fights."""
    if len(fights) != 2:
        raise ValueError("expected both Act 3 bosses")
    axes = ("inclusive_burst", *AXES[1:]) if inclusive else AXES
    values = [[r[k] for r in fights] for k in axes]
    if not all(0 <= v <= 1 for pair in values for v in pair):
        raise ValueError("invalid profile")
    # Both terms must refer to the SAME axis.
    return {
        k: 0.65 * max(pair) + 0.35 * min(pair)
        for k, pair in zip(AXES, values, strict=True)
    }


def blend(values):
    """Keep specialty peaks, with diminishing marginal credit for supporting evidence."""
    scores = tuple(values[k] for k in AXES)
    if not all(0 <= x <= 1 for x in scores):
        raise ValueError("invalid axis")
    return 0.65 * max(scores) + 0.35 * (1 - prod(1 - x for x in scores))


def utility(values, *, focus=None):
    """Optional taste selected before play, never inferred from the winning trace."""
    base = blend(values)
    if focus is None:
        return base
    if focus not in AXES:
        raise ValueError("unknown profile")
    return (base + values[focus]) / 2


def combine(fights, *, inclusive=False, focus=None):
    return utility(profile(fights, inclusive=inclusive), focus=focus)


def terminal(game, alpha=0.8, *, focus=None):
    if focus is not None and focus not in AXES:
        raise ValueError("unknown profile")
    if not 0 <= alpha <= 1 or type(game["won"]) is not bool:
        raise ValueError("invalid terminal input")
    if not game["won"]:
        return {"W": 0, "J": 0.0, "R": 0.0, "profiles": []}
    fights = [encounter(game["bosses"][i]) for i in sorted(game["bosses"], key=int)]
    s = combine(fights, focus=focus)
    return {"W": 1, "J": s, "R": reward(True, s, alpha), "profiles": fights}
