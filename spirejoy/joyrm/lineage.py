"""Follow actual simulator resource calls to distinct beneficiary plays.

A provider is a play index or an external entity (kind, instance). Unknown
providers never inherit the top frame. This is observational evidence only.
"""

from collections import Counter, defaultdict

from v9_score import Lots, finish_play

# Caller lines refer to the isolated simulator pinned in joy16_observe.
# These hooks emit resources from a passive effect, not the resolving card.
PASSIVES = {
    ("hooks.rs", 18886): "DarkEmbrace",
    ("hooks.rs", 19962): "DarkEmbrace",
    ("hooks.rs", 20991): "Vicious",
    ("lib.rs", 10919): "Automation",
}
CARD_HELPERS = {
    ("card_effects.rs", 2932),
    ("lib.rs", 10289),
    ("enchantment_hooks.rs", 812),
}


def resolve(site, node, nodes, installed):
    path, line, uid, slot = site
    if path.startswith("relic_effects/") and slot is not None:
        return ("relic", slot)
    if path.startswith("potions/"):
        return ("potion", None)
    if path.startswith(("relics/", "relic_effects/")):
        return ("unbound_relic", None)
    if passive := PASSIVES.get((path, line)):
        options = installed.get(passive, set())
        if len(options) == 1 and None not in options:
            return ("power", next(iter(options)))
        if len(options) > 1 and None not in options:
            return ("power_group", passive)
    if (
        (path.startswith("cards/") or (path, line) in CARD_HELPERS)
        and node is not None
        and nodes[node] == uid
    ):
        return ("play", node)
    return ("unknown", None)


def transfers(boss, graph):
    events = boss["events"]
    resources = boss.get("resources", [])
    if [k for k, _ in resources] != [
        j for j, (_, _, _, a) in events if a[0] in ("draw", "gain")
    ]:
        raise ValueError("incomplete or reordered resource ledger")
    origins = dict(resources)
    nodes = graph["nodes"]
    lo, n = boss["original"]
    original = range(lo, lo + n)
    stack = []
    installed = defaultdict(set)
    up, discards, arrivals = {}, {}, {}
    callers = {}
    counts = Counter()
    last = None
    for j, (t, en, _, a) in events:
        tag = a[0]
        if not t and last and tag == "power":
            continue
        if last != t:
            last = t
            bank = Lots()
            pending = set()
            discards.clear()
        top = stack[-1] if stack else None
        if tag == "power" and a[3]:
            if a[2] > 0:
                u = nodes.get(top)
                installed[a[1]].add(u if u in original else None)
            elif a[2] < 0:
                installed[a[1]].add(None)
        if tag == "gain" or (tag == "draw" and not a[3]):
            kind, source = resolve(origins[j], top, nodes, installed)
            counts[kind] += 1
            callers[j] = (kind, source)
            parents = set()
            if source is not None:
                parents.add((kind, source))
            if top is not None and kind != "play":
                counts["displaced"] += 1
                if kind == "relic":
                    counts["nested_relic"] += 1
            if tag == "gain":
                bank.gain(a[1], en, frozenset(parents))
                continue
        if tag == "draw":
            arrivals[a[1]] = set() if a[3] else parents
            discards.pop(a[1], None)
        elif tag == "gen" and a[3] == "hand":
            arrivals[a[1]] = {("play", top)} if top is not None and a[4] else set()
        elif tag == "burn":
            arrivals.pop(a[1], None)
            discards.pop(a[1], None)
        elif tag == "discard":
            discards[a[1]] = arrivals.pop(a[1], set()), top
        elif tag == "spend":
            for lot, _ in bank.use(a[1], en):
                pending.update(lot)
        elif tag == "potion":
            pending.clear()
        elif tag == "play":
            pred = arrivals.pop(a[1], set())
            if a[3] and a[1] in discards:
                pred, src = discards.pop(a[1])
                if src is not None:
                    pred.add(("play", src))
            if not a[3]:
                pred.update(pending)
                pending.clear()
            up[j] = pred
            if {k for typ, k in pred if typ == "play"} - set(graph["parents"][j]):
                raise ValueError("unwitnessed direct card provider")
            stack.append(j)
        elif tag == "finish":
            finish_play(stack, nodes, a[1])
    if stack or up.keys() != nodes.keys():
        raise ValueError("unreconciled play frames")
    return up, callers, counts
