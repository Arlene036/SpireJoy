"""Bounded evidence for persistent setup paid off by a later play.

The archive identifies status types but not the owner of a flash. This is a
conservative interaction proxy, not counterfactual attribution of damage.
Card names, power names, and the sizes of positive status stacks have no weights.
"""

from collections import Counter, defaultdict

from v9_score import Lots, raw, score


def receipts(events, trace):
    """Map resource production events to a play with a settled outcome."""
    paid = {}
    todo = []
    for outcome, node, _ in trace["ledger"]:
        todo.append(node)
        if events[outcome][1][3][0] == "hit":
            paid[outcome] = node
    settled = set()
    while todo:
        node = todo.pop()
        if node not in settled:
            settled.add(node)
            todo.extend(trace["parents"][node])

    hand, discarded = {}, {}
    pending = set()
    last = None
    for i, (turn, energy, block, event) in events:
        if turn != last:
            charges, shields = Lots(), Lots()
            pending.clear()
            discarded.clear()
            last = turn
        tag = event[0]
        if tag in ("draw", "gen"):
            u = event[1]
            discarded.pop(u, None)
            hand.pop(u, None)
            if (tag == "draw" and not event[3]) or (
                tag == "gen" and event[3] == "hand" and event[4]
            ):
                hand[u] = i
        elif tag == "discard":
            discarded[event[1]] = hand.pop(event[1], None)
        elif tag == "burn":
            hand.pop(event[1], None)
            discarded.pop(event[1], None)
        elif tag == "gain":
            charges.gain(event[1], energy, i)
        elif tag == "spend":
            pending.update(src for src, _ in charges.use(event[1], energy))
        elif tag == "play":
            u = event[1]
            origin = hand.pop(u, None)
            if event[3] and u in discarded:
                origin = discarded.pop(u)
            if i in settled:
                if origin is not None:
                    paid[origin] = i
                if not event[3]:
                    for src in pending:
                        paid[src] = i
            if not event[3]:
                pending.clear()
        elif tag == "block":
            shields.gain(event[1], block, i)
        elif tag == "incoming":
            for src, _ in shields.use(event[1], block):
                paid[src] = None
    return paid


def evidence(boss, trace):
    events = boss["events"]
    nodes = trace["nodes"]
    paid = receipts(events, trace)
    stack = []
    owner = {}
    # A status application can establish co-activation with productive
    # resource flow. It never establishes a damage amount or victim identity.
    flows = defaultdict(set)
    for i, (_, _, _, event) in events:
        tag = event[0]
        if tag == "play":
            stack.append(i)
        if stack:
            owner[i] = stack[-1]
            if tag in ("draw", "gen", "gain") and i in paid:
                flows[stack[-1]].add(i)
        if tag == "finish":
            stack.pop()

    ambiguous = set()
    sources = {}
    closed = set()
    activations = defaultdict(set)
    counts = Counter()
    for i, (t, _, _, event) in events:
        tag = event[0]
        if tag == "finish":
            closed.add(owner[i])
        elif tag == "power":
            _, kind, amount, player = event
            # Reject pre-existing, overlapping, off-scope and chained sources.
            if (
                t < 1
                or not player
                or amount <= 0
                or i not in owner
                or events[i - 1][1][3][0] in ("flash", "potion")
                or kind in sources
            ):
                ambiguous.add(kind)
            else:
                sources[kind] = owner[i]
        elif tag == "flash":
            kind = event[1]
            src = sources.get(kind)
            if src is None:
                # An earlier flash demonstrates a pre-existing status.
                ambiguous.add(kind)
                continue
            if kind in ambiguous or src not in closed or i + 1 >= len(events):
                continue
            j = i + 1
            later, _, _, result = events[j][1]
            active = owner.get(i)
            if later != t or t < 1 or owner.get(j) != active:
                continue
            channel = result[0]
            if channel == "power":
                if (
                    active is None
                    or result[3]
                    or result[2] <= 0
                    or result[1] == kind
                    or not flows[active]
                ):
                    continue
                channel = "status_with_paid_flow"
            elif j not in paid:
                continue
            # Outside a play there must be a different, observed consumer.
            # Passive damage and idle block accumulation cannot qualify.
            partner = active if active is not None else paid[j]
            if partner is None or nodes[partner] == nodes[src]:
                continue
            if active is None:
                if channel not in ("gen", "draw", "gain"):
                    continue
                t = events[partner][1][0]
            counts[channel] += 1
            # One activation per source/partner instance per turn. All flashes
            # inside one multi-draw or multi-hit play share this key.
            activations[t].add((nodes[src], nodes[partner]))
    peak = max(
        (len(a) + len(activations.get(t - 1, ())) for t, a in activations.items()),
        default=0,
    )
    return {
        "peak": peak,
        "unique": sum(map(len, activations.values())),
        "observed": dict(counts),
    }


def encounter(boss, table, role):
    trace = raw(boss, k=None, detail=True)
    base = score([trace], table, role)["S"]
    facts = evidence(boss, trace)
    # Two separate interactions within a two-turn window can fill at most
    # one quarter of the remaining score. No payment for elapsed time.
    revised = base + (1.0 - base) * min(facts["peak"], 2) / 8
    return base, revised, facts


def measure(game, table, role, counts=None):
    counts = Counter() if counts is None else counts
    counts["runs"] += 1
    if not game["won"]:
        return 0.0, 0.0
    if len(game["bosses"]) != 2:
        raise ValueError("both boss scores required")
    a, b = [encounter(boss, table, role) for boss in game["bosses"].values()]
    before, after = [(a[j] + b[j]) / 2 for j in (0, 1)]
    counts.update(
        wins=1,
        score_full_sum=before,
        score_effect_sum=after,
        increased=int(after > before),
        evidence=int(bool(a[2]["peak"] or b[2]["peak"])),
        saturated=int(before == 1),
        repeated=sum(f["peak"] >= 2 for _, _, f in (a, b)),
    )
    for _, _, f in (a, b):
        counts.update(f["observed"])
    return before, after
