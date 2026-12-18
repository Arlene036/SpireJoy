"""JoyRM 7. Terminal evidence for persistent growth, productive returns and gaps."""

from math import sqrt
from statistics import mean

from joyrm.realized import candidates, timeline
from joyrm.rise import GAP_WEIGHT, STRENGTH_CAP, closing_index
from joyrm.tandem import TandemRewardModel


def review(stranded, cards, recipes):
    """Abstain on unknown roles. Check every anchor, including secondary engines."""
    if not stranded:
        return []
    connected = set()
    lacks = {}
    for family, profile in candidates(cards, recipes):
        k = profile["anchor"]
        if profile["score"]:
            connected.add(k)
            for keys in profile["partners"].values():
                connected.update(keys)
        elif profile["missing"]:
            lacks.setdefault(k, {})[family] = profile["missing"]
    decisions = []
    for row in stranded:
        k = row["key"]
        if k in connected:
            why = "alternate_partner"
        elif k not in lacks:
            why = "unknown_role"
        elif {f for f, _ in row["draws"]} != {1, 2}:
            why = "one_fight"
        else:
            why = "unsupported"
        decisions.append({**row, "missing_roles": lacks.get(k, {}), "decision": why})
    return decisions


def fight_evidence(boss, deck, total):
    """Use player-scope hit amounts throughout combat. No points for extra turns."""
    events, plays = timeline(boss)
    levels = boss["strength"]
    floor = max(0, levels[boss["opening_index"]])
    retained = max(0, levels[closing_index(events)] - floor)
    # A card effect must have consumed a different permanent instance, or
    # supplied a non-regular draw. Neither cleanup nor self-exhaust qualifies.
    burns, extra = {}, {}
    for p in plays.values():
        for j, a in p.events["burn"]:
            if a[1] != p.uid and a[2] in deck:
                burns[j] = p.i
        for j, a in p.events["draw"]:
            if not a[3] and a[1] != p.uid:
                extra[j] = p.i
    made = set()
    last_burn = {}
    draws, first = {}, {}
    growth_hits, repeats = [], []
    points = damage = 0
    for i, (_, _, _, a) in events:
        if a[0] == "gen":
            made.add(a[1])
        if i in burns and a[1] not in made:
            last_burn[a[1]] = i
        if a[0] == "draw":
            draws[a[1]] = i
        if i not in plays:
            continue
        p = plays[i]
        hits = p.events["hit"]
        if not hits:
            continue
        amount = 0
        for j, hit in hits:
            n = hit[2] - max(0, hit[3])
            amount += n
            supported = min(retained, max(0, min(levels[i], levels[j]) - floor))
            if supported:
                points += n * supported / (STRENGTH_CAP + supported)
                growth_hits.append([i, j, supported, n])
        if p.generated or p.key not in deck:
            continue
        prev = first.get(p.uid)
        first[p.uid] = p
        d = draws.get(p.uid, -1)
        if not prev or prev.key != p.key or not prev.end < d < i:
            continue
        before = [j for uid, j in last_burn.items() if uid != p.uid and j < d]
        if d not in extra and not before:
            continue
        repeats.append(
            {
                "key": p.key,
                "uid": p.uid,
                "first": prev.i,
                "draw": d,
                "play": i,
                "turn": p.turn,
                "drawer": extra.get(d),
                "burn": max(before, default=None),
                "damage": amount,
            }
        )
        damage += amount
    if not 0 <= damage <= total or not 0 <= points <= total or total <= 0:
        raise ValueError("invalid attack coverage")
    return {
        "growth_hits": growth_hits,
        "growth_score": points / total,
        "returns": repeats,
        "repeated_damage": damage,
        "return_score": sqrt(damage / total),
    }


def components(p, c, u, s, e, d):
    base = 0.35 * p + 0.30 * c + 0.35 * u
    # Allocate bounded room to either style, with a smaller marginal effect
    # when both are present. Strength cannot erase the unsupported-role cost.
    repeat = (1 - base) * 0.25 * e
    growth = (1 - base - repeat) * 0.25 * s
    cost = GAP_WEIGHT * p * d
    return base + repeat + growth - cost, growth, repeat, cost


class EmberRewardModel(TandemRewardModel):
    version = "JoyRM/7"

    def evaluate(self, game):
        r = super().evaluate(game)
        if not game.get("won"):
            return r
        tags = {}
        for item in game["deck"]:
            k, upgraded = (item, False) if isinstance(item, str) else item
            tags.setdefault(k, set()).update(self.catalog[k][int(upgraded)])
        audit = review(r["stranded"], sorted(tags.items()), self.recipes)
        d = float(any(t["decision"] == "unsupported" for t in audit))
        evidence = [
            fight_evidence(b, tags, f["effective_damage"])
            for b, f in zip(game["bosses"].values(), r["fights"], strict=True)
        ]
        s = mean(f["growth_score"] for f in evidence)
        e = mean(f["return_score"] for f in evidence)
        joy, growth, repeat, cost = components(
            r["realized"], r["combat"], r["conversion"], s, e, d
        )
        if not 0 <= joy <= 1:
            raise ValueError("unbounded joy")
        r.update(
            tandem_reward=r["reward"],
            tandem_joy=r["joy"],
            tandem_cost=r["gap_cost"],
            tandem_bonus=r["growth_bonus"],
            audit=audit,
            evidence=evidence,
            off_axis=d,
            scaling=s,
            recurrence=e,
            return_bonus=repeat,
            growth_bonus=growth,
            gap_cost=cost,
            joy=joy,
            reward=0.1 + 0.9 * joy**2,
        )
        return r
