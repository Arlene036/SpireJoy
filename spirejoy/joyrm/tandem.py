"""JoyRM 6. Measure how much of each fight the witnessed engines actually delivered."""

from collections import Counter
from math import sqrt

from echo_spend import margin
from joyrm.echo import EchoRewardModel, units
from joyrm.realized import timeline
from joyrm.rise import GAP_WEIGHT, GROWTH_WEIGHT, STRENGTH_CAP, TURN_LIMIT
from v9_score import raw


def verify_returns(matches, traces):
    """A return whose only output is block needs evidence of demand.

    The local margin is a sensitivity test, not a simulated counterfactual.
    Save rejected evidence too, so that a zero can be audited.
    """
    rejected = []
    for m in matches:
        if m["family"] != "granted_return":
            continue
        for j, (rows, (events, plays)) in enumerate(
            zip(m["proofs"], traces, strict=True)
        ):
            keep = []
            for row in rows:
                if row["results"] == ["block"]:
                    p = plays[row["result_play"]]
                    row["margins"] = [margin(events, i) for i, _ in p.events["block"]]
                    if not any(t["gap"] > 0 for t in row["margins"]):
                        rejected.append({"fight": j + 1, "anchor": m["anchor"], **row})
                        continue
                keep.append(row)
            rows[:] = keep
        m["credit"] = m["gate"] = sum(units(m["family"], f) for f in m["proofs"]) / 4
    return rejected


def impact(boss, trace, matches, j, total):
    """Union over witnessed result nodes, then follow same-turn transfers.

    Each consumed block lot or effective hit is counted once, even when
    multiple engines support the same outcome. A ledger row is an allocation,
    so distinct FIFO lots consumed at one incoming event are additive.
    """
    events, plays = trace
    graph = raw(boss, k=TURN_LIMIT, detail=True)
    roots = {
        r["result_play"]
        for m in matches
        if m["credit"]
        for r in m["proofs"][j]
        if 1 <= r["turn"] <= TURN_LIMIT
    }
    if not roots.issubset(plays):
        raise ValueError("unknown engine result")
    live = set(roots)
    hits = set()
    for i, p in plays.items():
        if p.turn > TURN_LIMIT:
            continue
        if any(q in live and plays[q].turn == p.turn for q in graph["parents"][i]):
            live.add(i)
        hits.update(k for k, _ in p.events["hit"])
    incoming = sum(a[1] for _, (t, _, _, a) in events if t > 0 and a[0] == "incoming")
    packets = []
    damage = Counter()
    spent = 0
    for i, node, n in graph["ledger"]:
        t, _, _, a = events[i][1]
        if node not in live or t != plays[node].turn:
            continue
        if a[0] == "hit" and i in hits:
            damage[t] += n
        elif a[0] == "incoming":
            spent += n
        else:
            continue
        packets.append([i, node, n])
    covered = damage.total()
    if not 0 <= covered <= total or not 0 <= spent <= incoming or total <= 0:
        raise ValueError("invalid coverage")
    share = (covered + min(total / 2, spent)) / (total + min(total / 2, incoming))
    peak = max(damage.values(), default=0) / total
    return {
        "roots": sorted(roots),
        "packets": packets,
        "damage": covered,
        "spent": spent,
        "demand": incoming,
        "share": share,
        "peak": peak,
        "score": (sqrt(share) + sqrt(peak)) / 2,
    }


def components(p, c, u, s, d):
    """Sustained growth can fill a gap in build evidence but cannot stack with it."""
    base = 0.35 * p + 0.30 * c + 0.35 * u
    cost = GAP_WEIGHT * d * p
    bonus = max(0.0, GROWTH_WEIGHT * s - (0.35 * p - cost))
    joy = base + bonus - cost
    return joy, bonus, cost


class TandemRewardModel(EchoRewardModel):
    version = "JoyRM/6"

    def evaluate(self, game):
        sheet = super().evaluate(game)
        if not game.get("won"):
            return sheet
        bosses = list(game["bosses"].values())
        traces = [timeline(b) for b in bosses]
        matches = sheet["matches"]
        rejected = verify_returns(matches, traces)
        matches.sort(key=lambda m: -m["credit"])
        p = matches[0]["credit"] if matches else 0.0
        results = [
            impact(b, t, matches, j, f["effective_damage"])
            for j, (b, t, f) in enumerate(
                zip(bosses, traces, sheet["fights"], strict=True)
            )
        ]
        u = sum(r["score"] for r in results) / 2
        for f in sheet["growth"]:
            v = f["sustained"]
            f["score"] = v / (v + STRENGTH_CAP)
        s = sum(f["score"] for f in sheet["growth"]) / 2
        joy, bonus, cost = components(p, sheet["combat"], u, s, sheet["off_axis"])
        if not 0 <= joy <= 1:
            raise ValueError("unbounded reward")
        sheet.update(
            echo_reward=sheet["reward"],
            echo_joy=sheet["joy"],
            echo_bonus=sheet["growth_bonus"],
            echo_realized=sheet["realized"],
            rejected_returns=rejected,
            impacts=results,
            conversion=u,
            realized=p,
            credited=matches[0]["family"] if p else None,
            scaling=s,
            growth_bonus=bonus,
            gap_cost=cost,
            joy=joy,
            reward=0.1 + 0.9 * joy,
        )
        return sheet
