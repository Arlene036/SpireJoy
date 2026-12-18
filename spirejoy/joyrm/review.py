"""Post-score checks. Never imported by the policy optimizer or payout function."""

from joyrm.evidence import audit as base_audit


def overlap(boss, proofs):
    """How much linked damage has a matched result play in its ancestry?

    Each result play is identified by its exact encounter index. Neither
    reusing a name nor matching a turn suffices. Include the damaging play.
    """
    from v9_score import raw

    events = boss["events"]
    limit = max(1, max(t for _, (t, *_) in events))
    graph = raw(boss, k=limit, detail=True)
    results = {p["result_play"] for p in proofs}
    player = set()
    stopped = set()
    for i, (t, _, _, event) in events:
        if event[0] == "enemy":
            stopped.add(t)
        if t and t not in stopped:
            player.add(i)
    linked = shared = 0
    witnesses = set()
    for hit, node, damage in graph["ledger"]:
        turn, _, _, event = events[hit][1]
        if hit not in player or event[0] != "hit":
            continue
        stack, seen = [node], set()
        transfer = False
        while stack:
            i = stack.pop()
            if i in seen or i not in player or events[i][1][0] != turn:
                continue
            seen.add(i)
            for j in graph["parents"][i]:
                if j in player and events[j][1][0] == turn:
                    transfer |= events[j][1][3][1] != events[i][1][3][1]
                    stack.append(j)
        if transfer:
            linked += damage
            if seen & results:
                shared += damage
                witnesses.update(seen & results)
    return {"linked": linked, "shared": shared, "results": sorted(witnesses)}


def alignment(game, sheet):
    """Hold the paid choice fixed. Damage is only one type of outcome."""
    pairs = sheet.get("matches", [])
    fights = []
    for i, boss in enumerate(game.get("bosses", {}).values()):
        proofs = pairs[0]["proofs"][i] if sheet.get("credited") else []
        row = overlap(boss, proofs)
        if row["linked"] != sheet["fights"][i]["linked_damage"]:
            raise ValueError("inconsistent damage ledger")
        fights.append(row)
    total = sum(f["linked"] for f in fights)
    shared = sum(f["shared"] for f in fights)
    return {
        "fights": fights,
        "linked": total,
        "shared": shared,
        "share": shared / total if total else None,
    }


def audit(model, game, sheet):
    details = base_audit(model, game, sheet)
    if sheet.get("version") == "JoyRM/3" and "won" in game:
        details["alignment"] = alignment(game, sheet)
    return details
