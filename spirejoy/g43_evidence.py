"""Evaluation only. Attribute actual hits to distinct same-turn generation actions."""

from collections import Counter, defaultdict

from g38_receipts import receipts
from g39_cards import PAIRS, first, follow
from g42_receipts import payment
from joyrm.realized import timeline


def production(plays):
    # One producer playing multiple copies is one batch. Several hits from the
    # same generated instance, and spending a card next turn, cannot double count.
    generated = {}
    for src in plays.values():
        for i, e in src.events["gen"]:
            if e[3] == "hand" and e[4]:
                if e[1] in generated:
                    raise ValueError("duplicate generated instance")
                generated[e[1]] = (src.turn, src.i, i)
    hits = defaultdict(set)
    for p in plays.values():
        if p.auto or not p.generated or p.uid not in generated:
            continue
        turn, source, created = generated[p.uid]
        if (
            turn == p.turn
            and created < p.i
            and any(e[5][0] == "self" for _, e in p.events["hit"])
        ):
            hits[turn].add(source)
    return bool(generated), max(map(len, hits.values()), default=0)


def proof(g, h, row):
    battles = [b for _, b in sorted(g["bosses"].items(), key=lambda kv: int(kv[0]))]
    flags = set()
    for b in battles:
        flags.update(receipts(b))
        if h == "Silent":
            made, groups = production(timeline(b)[1])
            if made:
                flags.add("supply")
            if groups:
                flags.add("supply_hit")
            if groups >= 2:
                flags.add("supply_repeat")
                if b["cleared"]:
                    flags.add("supply_repeat_clear")
    if "used" in flags:
        flags.update(set().union(*(payment(b) for b in battles)))
    for src, dest in (
        ("trigger", "discard_auto"),
        ("settled", "discard_payoff"),
        ("triple", "triple"),
    ):
        if bool(row[dest]) != (src in flags):
            raise ValueError("inconsistent battle accounts")
    cards = {}
    for c in sorted(PAIRS.keys() & row["usage"].keys()):
        later = battles[first(g, c) :]
        outcomes = [follow(b, c) for b in later]
        info = cards[c] = {"acquired": 1, "with_later": int(bool(later))}
        for k, n in sum(outcomes, Counter()).items():
            info[k + "_events"] = n
            info[k + "_runs"] = int(n > 0)
        info["repeated_payoff"] = int(
            any(v["wave_poison"] >= 2 or v["auto_after_mark"] >= 2 for v in outcomes)
        )
    return sorted(flags), cards
