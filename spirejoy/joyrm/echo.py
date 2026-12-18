"""JoyRM 5. Cross-turn receipts from state transitions on individual card instances."""

from collections import defaultdict

from joyrm.realized import timeline
from joyrm.rise import (
    GAP_WEIGHT,
    GROWTH_WEIGHT,
    TURN_LIMIT,
    RiseRewardModel,
    closing_index,
)


def observations(boss):
    """Validate the parallel public-state observer. Unknown owners don't qualify."""
    events = boss["events"]
    rows = boss.get("observed")
    if not isinstance(rows, list) or len(events) != len(rows):
        raise ValueError("missing per-event state")
    owners, grants = [], []
    for i, (owner, uids) in enumerate(rows):
        a = events[i][1][3]
        if (
            owner is not None
            and a[0] != "flash"
            or not isinstance(uids, list)
            or any(type(u) is not int or u <= 0 for u in uids)
            or len(set(uids)) != len(uids)
        ):
            raise ValueError("invalid event state")
        owners.append(owner)
        grants.append(set(uids))
    return owners, grants


def source_index(plays, deck):
    """Only use player effects with a unique permanent source identity."""
    by_status = defaultdict(dict)
    for p in plays.values():
        for _, a in p.events["power"]:
            if a[2] > 0 and a[3]:
                by_status[a[1]].setdefault(
                    p.key if not p.generated and p.key in deck else None, p
                )
    return {
        status: next(iter(entries.values()))
        for status, entries in by_status.items()
        if None not in entries and len(entries) == 1
    }


def lookback(boss, deck):
    events, plays = timeline(boss)
    owners, grants = observations(boss)
    sources = source_index(plays, deck)
    end = closing_index(events)
    levels = boss["strength"]
    floor = max(0, levels[boss["opening_index"]])
    by_finish = {p.end: p for p in plays.values()}
    growth = defaultdict(dict)
    tags = {}
    links = defaultdict(list)
    for i, (turn, _, _, event) in events[:end]:
        if event[0] != "flash" or not turn or owners[i] != "self":
            continue
        status = event[1]
        core = sources.get(status)
        if not core or core.end >= i:
            continue
        next_turn, _, _, next_event = events[i + 1][1]
        # The event callback precedes the state change. Inspect the next sample.
        fresh = grants[i + 1] - grants[i]
        if len(fresh) == 1:
            uid = next(iter(fresh))
            j = i - 1
            while j > core.end and events[j][1][3][0] in ("hit", "block", "flash"):
                j -= 1
            prior = by_finish.get(j)
            if (
                prior
                and prior.turn == turn
                and prior.uid == uid
                and not prior.auto
                and prior.i > core.end
                and not prior.generated
                and prior.key in deck
                and prior.key != core.key
            ):
                tags.setdefault(uid, (core, status, prior, i))
        if (
            not core.turn < turn <= TURN_LIMIT
            or next_turn != turn
            or i + 2 > end
            or next_event[:2] != ["power", "Strength"]
            or not next_event[3]
            or next_event[2] <= 0
            or levels[end] <= floor
            or levels[i + 2] <= max(floor, levels[i + 1])
        ):
            continue
        bucket = growth[core.key, status]
        for q in plays.values():
            if (
                q.turn != turn
                or q.i <= i + 1
                or q.generated
                or q.key not in deck
                or q.key == core.key
                or levels[q.i] < levels[i + 2]
            ):
                continue
            hits = [h for h, _ in q.events["hit"] if levels[h] >= levels[i + 2]]
            if not hits or turn in bucket and len(hits) <= len(bucket[turn]["hits"]):
                continue
            bucket[turn] = {
                "kind": "growth",
                "turn": turn,
                "anchor_play": core.i,
                "flash": i,
                "partner": q.key,
                "partner_play": q.i,
                "result_play": q.i,
                "additional_plays": [],
                "delta": levels[i + 2] - levels[i + 1],
                "hits": hits,
            }
    for (key, status), turns in growth.items():
        if len(turns) >= 2:
            links["delayed_growth", key, status] = list(turns.values())
    seen_auto = set()
    seen_returned = set()
    for p in plays.values():
        if not p.auto:
            continue
        first = p.uid not in seen_auto
        seen_auto.add(p.uid)
        if p.uid not in tags or p.generated or not p.outcome():
            continue
        core, status, prior, i = tags[p.uid]
        provider = plays.get(p.source)
        if (
            not provider
            or provider.generated
            or provider.key not in deck
            or provider.turn != p.turn
            or not prior.turn < p.turn
            or p.key != prior.key
            or not provider.i > i
            or any(p.uid not in u for u in grants[i + 1 : p.i + 1])
            or not first
            and p.uid not in seen_returned
        ):
            continue
        discard = next(
            (j for j, e in provider.events["discard"] if j < p.i and e[1] == p.uid),
            None,
        )
        if discard is None:
            continue
        seen_returned.add(p.uid)
        results = [k for k in ("hit", "gain", "block") if p.seen(k)]
        if p.drawn():
            results.append("draw")
        links["granted_return", core.key, status].append(
            {
                "kind": "granted",
                "turn": p.turn,
                "anchor_play": core.i,
                "flash": i,
                "instance": p.uid,
                "initial_turn": prior.turn,
                "partner": provider.key,
                "partner_play": provider.i,
                "result_play": p.i,
                "additional_plays": [prior.i],
                "discard": discard,
                "results": results,
            }
        )
    return links


def units(family, rows):
    if family == "delayed_growth":
        return (
            1 + int(any(len(r["hits"]) >= 2 for r in rows))
            if len({r["turn"] for r in rows}) >= 2
            else 0
        )
    return min(2, len({r["result_play"] for r in rows}))


def delayed(game):
    deck = {k if isinstance(k, str) else k[0] for k in game["deck"]}
    logs = [lookback(b, deck) for b in game["bosses"].values()]
    for signature in sorted(set().union(*logs)):
        family, key, status = signature
        rows = [f.get(signature, []) for f in logs]
        credit = sum(units(family, r) for r in rows) / 4
        yield {
            "family": family,
            "anchor": key,
            "status": status,
            "potential": 1.0,
            "proofs": rows,
            "credit": credit,
            "gate": credit,
        }


class EchoRewardModel(RiseRewardModel):
    version = "JoyRM/5"

    def evaluate(self, game):
        sheet = super().evaluate(game)
        if not game.get("won"):
            return sheet
        # The legacy skill heuristic could credit an intrinsically automatic card.
        # Replace this one path with direct evidence of a newly acquired ability.
        regular = [m for m in sheet["matches"] if m["family"] != "skill_reuse"]
        matches = regular + list(delayed(game))
        matches.sort(key=lambda m: -m["credit"])
        p = matches[0]["credit"] if matches else 0.0
        base = (p + sheet["combat"]) / 2
        bonus = GROWTH_WEIGHT * sheet["scaling"] * (1 - base)
        cost = GAP_WEIGHT * sheet["off_axis"] * p
        joy = base + bonus - cost
        sheet.update(
            prior_reward=sheet["reward"],
            prior_realized=sheet["realized"],
            matches=matches,
            realized=p,
            credited=matches[0]["family"] if p else None,
            growth_bonus=bonus,
            gap_cost=cost,
            joy=joy,
            reward=0.1 + 0.9 * joy,
        )
        return sheet
