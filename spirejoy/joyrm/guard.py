"""Audit spending of linked block separately from damage. No policy inputs.

Events are attributed conservatively with the same turn-local resource ledger
as the damage score. A block gain alone or a fully absorbed hit with no parent
play does not establish a link between cards.
"""

from collections import Counter

from joyrm.realized import timeline


def protection(fight, proofs):
    from v9_score import raw

    events = fight["events"]
    graph = raw(fight, k=max(1, max(e[1][0] for e in events)), detail=True)
    _, plays = timeline(fight)
    linked = set()
    for i, p in plays.items():
        for j in graph["parents"][i]:
            if (
                j in plays
                and plays[j].turn == p.turn
                and (j in linked or plays[j].uid != p.uid)
            ):
                linked.add(i)
    claimed = {row["result_play"] for row in proofs}
    total = sum(e[1] for _, (_, _, _, e) in events if e[0] == "incoming")
    money = Counter()
    for event, node, n in graph["ledger"]:
        t, _, _, e = events[event][1]
        if (
            e[0] == "incoming"
            and node in linked
            and t == plays[node].turn
            and plays[node].seen("block")
        ):
            money[node] += n
    if not 0 <= sum(money.values()) <= total:
        raise ValueError("block counted twice")
    via_discard = {i for i in money if plays[i].source in plays}
    return {
        "absorbed": total,
        "linked": sum(money.values()),
        "plays": len(money),
        "discard_auto": len(via_discard),
        "outside_proofs": len(money.keys() - claimed),
        "turns": len({plays[i].turn for i in money}),
    }


def audit(game, receipt):
    if not game["won"]:
        return {}
    totals = Counter()
    for j, f in enumerate(game["bosses"].values()):
        proofs = [p for m in receipt["matches"] if m["credit"] for p in m["proofs"][j]]
        r = protection(f, proofs)
        totals.update(r)
        totals["fights_with_links"] += r["linked"] > 0
    return dict(totals)


def summary(pairs):
    counts = Counter()
    for game, sheet in pairs:
        r = audit(game, sheet)
        if not r:
            continue
        counts["wins"] += 1
        counts["linked"] += r["linked"] > 0
        counts["both"] += r["fights_with_links"] == 2
        counts["discard_auto"] += r["discard_auto"] > 0
        counts["outside_proofs"] += r["outside_proofs"] > 0
        counts["no_match"] += r["linked"] > 0 and sheet["realized"] == 0
        counts["no_match_low_combat"] += (
            r["linked"] > 0 and sheet["realized"] == 0 and sheet["combat"] < 0.3
        )
        counts["absorbed_amount"] += r["absorbed"]
        counts["linked_amount"] += r["linked"]
    return dict(counts)
