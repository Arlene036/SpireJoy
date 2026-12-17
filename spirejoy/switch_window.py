"""Post-fit only. How much of repeated discard autoplay can this reward observe?"""

from collections import Counter

from v9_score import finish_play, raw


def autoplay(boss, *, within_turn=False):
    events = boss["events"]
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    pending, active = {}, []
    scope = graph["nodes"]
    auto = {}
    for i, (t, _, _, e) in events:
        tag = e[0]
        if tag == "finish":
            finish_play(active, scope, e[1])
        elif tag == "enemy":
            pending.clear()
        elif tag in ("draw", "gen", "burn"):
            pending.pop(e[1], None)
        elif tag == "discard":
            pending.pop(e[1], None)
            if active and scope[active[-1]] != e[1]:
                pending[e[1]] = t
        elif tag == "play":
            if pending.pop(e[1], None) == t and e[3]:
                auto[i] = t
            active.append(i)
    hits, spent = set(), set()
    for i, node, amount in graph["ledger"]:
        dest = hits if events[i][1][3][0] == "hit" else spent
        todo = [node]
        while todo:
            q = todo.pop()
            if q not in dest:
                dest.add(q)
                todo.extend(graph["parents"][q])
    triggered = set(auto)
    if within_turn:
        # Count distinct automatic play scopes with a same-turn path to
        # damage or spent block. Paths may share one downstream outcome.
        resolved = set()
        for i, node, amount in graph["ledger"]:
            t = events[i][1][0]
            todo = [node]
            while todo:
                j = todo.pop()
                if j in resolved or events[j][1][0] != t:
                    continue
                resolved.add(j)
                todo.extend(graph["parents"][j])

        def multiple(ids):
            return any(n >= 2 for n in Counter(auto[j] for j in ids).values())

        return Counter(
            automatic_twice=int(multiple(triggered)),
            productive_twice=int(multiple(triggered & resolved)),
        )
    return Counter(
        automatic=len(auto),
        reaches_hit=len(triggered & hits),
        reaches_block_only=len((triggered & spent) - hits),
        no_traced_return=len(triggered - (hits | spent)),
        repeated_fights=int(len(set(auto.values())) >= 2),
    )


def summarize_autoplay(game):
    if not game["won"]:
        return {}
    c = Counter()
    for boss in game["bosses"].values():
        c.update(autoplay(boss))
    c["any_run"] = int(c["automatic"] > 0)
    c["recurring_run"] = int(c["repeated_fights"] > 0)
    return c
