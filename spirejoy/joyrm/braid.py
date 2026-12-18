"""JoyRM 9.1. Require a supported source as well as a beneficiary of growth."""

from collections import Counter
from statistics import mean

from joyrm.echo import source_index
from joyrm.ember import components
from joyrm.realized import timeline
from joyrm.rise import STRENGTH_CAP, closing_index
from joyrm.wake import WakeRewardModel


def stranded_cost(rows):
    """Separate missing functions from weak evidence of repeated dead draws."""
    grades = []
    for r in rows:
        turns = {tuple(d) for d in r["draws"]}
        both = len({f for f, _ in turns}) == 2
        if r["decision"] == "unsupported" and both and r["missing_roles"]:
            grade = 1.0
        elif r["decision"] == "one_fight" and len(turns) >= 2 and r["missing_roles"]:
            grade = 0.5
        elif r["decision"] == "unknown_role" and both and len(turns) >= 3:
            grade = 0.25
        else:
            grade = 0.0
        grades.append(dict(r, severity=grade))
    return grades, max((r["severity"] for r in grades), default=0.0)


def debit(lots, amount):
    # Any reduction erases the oldest witnessed quantity first, even when
    # the same combat also has unattributed gains. A refill cannot revive it.
    while amount and lots:
        i = next(iter(lots))
        used = min(lots[i], amount)
        amount -= used
        lots[i] -= used
        if lots[i] == 0:
            del lots[i]


def retained(b, deck):
    events, plays = timeline(b)
    start = b["opening_index"]
    end = closing_index(events)
    strength = b["strength"]
    floor = max(0, strength[start])
    sources = source_index(plays, deck)
    direct = {
        i: p
        for p in plays.values()
        if not p.generated and p.key in deck
        for i, a in p.events["power"]
        if a[1] == "Strength" and a[3]
    }
    grants = {}
    live = Counter()
    for i in range(max(1, start), end):
        t, _, _, a = events[i][1]
        before = max(0, strength[i] - floor)
        after = max(0, strength[i + 1] - floor)
        delta = after - before
        if delta < 0:
            debit(live, -delta)
        if (
            delta <= 0
            or not t
            or a[:2] != ["power", "Strength"]
            or not a[3]
            or a[2] != strength[i + 1] - strength[i]
            or a[4][0] != "self"
            or a[4][1] not in ("self", None)
        ):
            continue
        p = direct.get(i)
        prev = events[i - 1][1][3]
        mode = "direct"
        if prev[0] == "flash":
            # Do not charge the currently resolving card with a passive trigger.
            p = sources.get(prev[1])
            if not p or p.end >= i - 1 or prev[2] != "self" or events[i - 1][1][0] != t:
                continue
            mode = "trigger"
        if p is None or p.i <= start:
            continue
        if mode == "direct":
            if "strength" not in deck.get(p.key, ()):
                continue
        elif b["observed"][i - 1][0] != "self" or t <= p.turn:
            # A unique earlier status, its observed owner and a later trigger
            # supply dynamic evidence even when the static role is missing.
            continue
        grants[i] = {"key": p.key, "play": p.i, "mode": mode, "gain": delta}
        live[i] = delta
    if live.total() > max(0, strength[end] - floor):
        raise ValueError("growth exceeds closing amount")
    return [dict(index=i, kept=live[i], **g) for i, g in grants.items()]


def credit(grants, b, evidence, deck, total):
    # Retain a separate ledger. An earlier gain must still survive at the end.
    # Attribute hits to an independent beneficiary, with no bonus for extra turns.
    hits = []
    events, plays = timeline(b)
    paid = 0.0
    for play, hit, ceiling, n in evidence["growth_hits"]:
        p = plays[play]
        if p.generated or p.key not in deck or events[hit][1][3][5][0] != "self":
            continue
        sources = {
            str(g["index"]): g["kept"]
            for g in grants
            if g["kept"] and g["index"] < play and g["key"] != p.key
        }
        x = min(ceiling, sum(sources.values()))
        if x:
            hits.append(
                {
                    "play": play,
                    "hit": hit,
                    "key": p.key,
                    "amount": x,
                    "damage": n,
                    "sources": sources,
                }
            )
            paid += n * x / (STRENGTH_CAP + x)
    score = paid / total
    if not 0 <= score <= evidence["growth_score"] + 1e-9:
        raise ValueError("unbacked growth")
    return {"grants": grants, "hits": hits, "score": score}


class BraidRewardModel(WakeRewardModel):
    version = "JoyRM/9.1"

    def evaluate(self, game):
        r = super().evaluate(game)
        if not game.get("won"):
            return r
        deck = {}
        for entry in game["deck"]:
            k, up = (entry, False) if isinstance(entry, str) else entry
            deck.setdefault(k, set()).update(self.catalog[k][int(up)])
        flow = [
            credit(retained(b, deck), b, e, deck, f["effective_damage"])
            for b, e, f in zip(
                game["bosses"].values(), r["evidence"], r["fights"], strict=True
            )
        ]
        s = mean(f["score"] for f in flow)
        grades, d = stranded_cost(r["audit"])
        j, growth, repeat, cost = components(
            r["realized"], r["combat"], r["conversion"], s, r["recurrence"], d
        )
        if not 0 <= j <= 1:
            raise ValueError("invalid terminal joy")
        r.update(
            wake_reward=r["reward"],
            wake_joy=r["joy"],
            wake_scaling=r["scaling"],
            wake_cost=r["gap_cost"],
            growth_flow=flow,
            audit=grades,
            scaling=s,
            off_axis=d,
            growth_bonus=growth,
            return_bonus=repeat,
            gap_cost=cost,
            joy=j,
            reward=0.1 + 0.9 * j * j,
        )
        return r
