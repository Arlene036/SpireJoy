"""Offline probe for delayed use. No intervention, learned weights or score changes."""

from joyrm.realized import INSTALL, timeline


def witnesses(events, plays, matches):
    """Require adjacent status flash, a later discard, same instance and a result."""
    for m in matches:
        statuses = INSTALL.get(m["family"])
        if not statuses or not m["potential"]:
            continue
        for core in plays.values():
            if core.key != m["anchor"] or core.generated:
                continue
            active = {
                e[1]
                for _, e in core.events["power"]
                if e[1] in statuses and e[2] > 0 and e[3]
            }
            if not active:
                continue
            tagged = {}
            seen_auto = set()
            for p in plays.values():
                if p.auto:
                    if (
                        p.source in plays
                        and p.uid in tagged
                        and p.uid not in seen_auto
                        and p.outcome()
                    ):
                        first = tagged[p.uid]
                        if (
                            first.turn < p.turn
                            and p.source > first.end
                            and plays[p.source].turn == p.turn
                        ):
                            yield {
                                "family": m["family"],
                                "anchor": m["anchor"],
                                "instance": p.uid,
                                "initial": first.i,
                                "turn": first.turn,
                                "discard": p.source,
                                "return": p.i,
                                "return_turn": p.turn,
                                "result": p.key,
                                "covered": any(
                                    row["result_play"] == p.i
                                    for row in m["local_proofs"]
                                ),
                            }
                    seen_auto.add(p.uid)
                elif (
                    p.i > core.end
                    and not p.generated
                    and p.key != core.key
                    and p.end + 1 < len(events)
                ):
                    turn, _, _, event = events[p.end + 1][1]
                    if (
                        turn == p.turn
                        and event[0] == "flash"
                        and len(event) >= 3
                        and event[1] in active
                        and event[2] == "self"
                    ):
                        tagged[p.uid] = p


def audit(game, sheet):
    if not game["won"]:
        return []
    result = []
    for j, boss in enumerate(game["bosses"].values()):
        matches = [
            dict(m, local_proofs=m["proofs"][j])
            for m in sheet["matches"]
            if m["family"] in INSTALL and m["potential"]
        ]
        if not matches:
            continue
        events, plays = timeline(boss)
        seen = set()
        for row in witnesses(events, plays, matches):
            key = (row["family"], row["anchor"], row["return"])
            if key not in seen:
                result.append({**row, "fight": j + 1})
                seen.add(key)
    return result
