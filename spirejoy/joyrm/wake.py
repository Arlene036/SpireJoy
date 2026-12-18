"""JoyRM 8. Independently auditable terminal scoring with delayed effects."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import mean

from joyrm.ember import EmberRewardModel, components
from joyrm.realized import timeline
from v9_score import raw

WIDTHS = {"hit": 5, "power": 4, "flash": 2, "play": 5, "finish": 3}


def thin(game):
    if "bosses" not in game:
        return game

    def strip(row):
        index, (turn, energy, block, e) = row
        width = WIDTHS.get(e[0])
        if width is not None and len(e) != width + 1:
            raise ValueError("missing status telemetry")
        return [index, [turn, energy, block, e[:width]]]

    return {
        **game,
        "bosses": {
            k: {**b, "events": [strip(r) for r in b["events"]]}
            for k, b in game["bosses"].items()
        },
    }


def snapshot(view):
    out = {}
    for target, rows in view:
        for kind, uid, n in rows:
            key = (target, kind, uid)
            if key in out:
                raise ValueError("duplicate status instance")
            out[key] = n
    return out


def reconcile(bound, key, n):
    """Discard observed decreases from attributed lots first, oldest first.
    An external increase never adds any attributed quantity.
    """
    previous, lots = bound.get(key, (0, []))
    debit = max(0, previous - n)
    while debit and lots:
        q, sources = lots[0]
        if debit < q:
            lots[0] = (q - debit, sources)
            break
        debit -= q
        lots.pop(0)
    bound[key] = (n, lots)
    return lots


def packets(boss, deck):
    """Observe only a new instance or a continuation of a witnessed instance.
    A transfer or second distinct card must be present BEFORE the paid tick.
    """
    events, plays = timeline(boss)
    parents = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)[
        "parents"
    ]
    last = {t: i for i, (t, _, _, a) in events if t and a[0] == "finish"}
    bound = {}
    stack = []
    samples = []
    for i, (turn, _, _, a) in events:
        tag = a[0]
        if tag == "play":
            if stack:
                stack[-1]["nested"] = True
            before = snapshot(a[-1])
            for key in list(bound):
                reconcile(bound, key, before.get(key, 0))
            stack.append(
                {
                    "node": i,
                    "uid": a[1],
                    "before": before,
                    "gain": Counter(),
                    "nested": False,
                }
            )
        elif tag == "power" and stack and not a[3] and a[2] > 0:
            target, by = a[4]
            if by in ("self", None):
                stack[-1]["gain"][target, a[1]] += a[2]
        elif tag == "finish":
            row = stack.pop()
            if row["uid"] != a[1]:
                raise ValueError("unbalanced play")
            node = row["node"]
            p = plays.get(node)
            after = snapshot(a[-1])
            for key in list(bound):
                reconcile(bound, key, after.get(key, 0))
            for key, n in after.items():
                prior = row["before"].get(key, 0)
                delta = n - prior
                if delta <= 0:
                    continue
                # Reject increments with another possible source. Never inherit
                # initial stacks from an unrelated or unobserved application.
                if (
                    not p
                    or p.generated
                    or p.key not in deck
                    or row["nested"]
                    or turn != p.turn
                    or delta != row["gain"][key[:2]]
                    or sum(k[:2] == key[:2] for k in after) != 1
                ):
                    continue
                sources = {p.key: node}
                for q in sorted(parents[node]):
                    other = plays.get(q)
                    if (
                        other
                        and other.turn == turn
                        and not other.generated
                        and other.key in deck
                        and other.uid != p.uid
                    ):
                        sources.setdefault(other.key, q)
                reconcile(bound, key, n).append((delta, sources))
        elif (
            tag == "hit" and not stack and turn in last and i > last[turn] and not a[4]
        ):
            dealer, amount, states = a[5]
            loss = max(0, a[2] - max(0, a[3]))
            if dealer is not None or not loss or loss > amount:
                continue
            choices = []
            for name, uid, n in states:
                k = (a[1], name, uid)
                lots = reconcile(bound, k, n)
                if n >= 2:
                    sources = {k: i for _, links in lots for k, i in links.items()}
                    choices.append((k, n, sources, sum(v for v, _ in lots)))
            samples.append((i, turn, loss, amount, choices))
    if stack:
        raise ValueError("unclosed plays")
    return samples


def match(samples, shift=0):
    """Shift amounts within one fight for a falsification control."""
    groups = defaultdict(list)
    for j, (i, t, n, _, choices) in enumerate(samples):
        amount = samples[(j + shift) % len(samples)][3]
        pool = [c for c in choices if c[1] == amount]
        if len(pool) != 1 or not pool[0][2]:
            continue
        key, _, sources, supported = pool[0]
        groups[key].append(
            {
                "index": i,
                "turn": t,
                "amount": amount,
                "damage": n,
                "supported": min(n, supported),
                "sources": sources,
            }
        )
    return [
        dict(row, target=k[0], kind=k[1], instance=k[2])
        for k, rows in groups.items()
        for row in rows
        if any(row["turn"] != x["turn"] and row["amount"] != x["amount"] for x in rows)
    ]


def delayed(boss, deck, f):
    samples = packets(boss, deck)
    rows = match(samples)
    linked = [r for r in rows if len(r["sources"]) >= 2]
    gain = sum(r["supported"] for r in linked)
    total = f["effective_damage"]
    if not 0 <= gain <= total - f["linked_damage"]:
        raise ValueError("overlapping damage")
    turns = max(f["productive_turns"], len({r["turn"] for r in linked}))
    score = sqrt((f["linked_damage"] + gain) / total) * (
        0.75 + 0.25 * min(1, turns / 2)
    )
    return {
        "packets": rows,
        "eligible": sum(r[2] for r in samples),
        "matched": sum(r["damage"] for r in rows),
        "linked": gain,
        "score": score,
    }


def recent(boss, evidence, total):
    events = boss["events"]
    kept = []
    dropped = []
    for r in evidence["returns"]:
        burn = r["burn"]
        fresh = (
            burn is not None
            and r["first"] < burn < r["draw"]
            and 0 <= r["turn"] - events[burn][1][0] <= 1
        )
        (kept if fresh or r["drawer"] is not None else dropped).append(r)
    n = sum(x["damage"] for x in kept)
    return dict(
        evidence,
        returns=kept,
        excluded=dropped,
        repeated_damage=n,
        return_score=sqrt(n / total),
    )


class WakeRewardModel(EmberRewardModel):
    version = "JoyRM/8"

    def evaluate(self, game):
        r = super().evaluate(thin(game))
        if not game.get("won"):
            return r
        deck = {k if isinstance(k, str) else k[0] for k in game["deck"]}
        evidence = []
        tails = []
        for b, f, v in zip(
            game["bosses"].values(), r["fights"], r["evidence"], strict=True
        ):
            tails.append(delayed(b, deck, f))
            evidence.append(recent(b, v, f["effective_damage"]))
        c = mean(t["score"] for t in tails)
        e = mean(v["return_score"] for v in evidence)
        joy, growth, repeat, cost = components(
            r["realized"], c, r["conversion"], r["scaling"], e, r["off_axis"]
        )
        if not 0 <= joy <= 1:
            raise ValueError("invalid terminal score")
        r.update(
            ember_reward=r["reward"],
            ember_joy=r["joy"],
            direct_combat=r["combat"],
            early_recurrence=r["recurrence"],
            delayed=tails,
            evidence=evidence,
            combat=c,
            recurrence=e,
            joy=joy,
            growth_bonus=growth,
            return_bonus=repeat,
            gap_cost=cost,
            reward=0.1 + 0.9 * joy**2,
        )
        return r
