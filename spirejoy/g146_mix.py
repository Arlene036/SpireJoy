"""Describe where apparent drafting changes originate in paired games."""

import json
from collections import Counter, defaultdict
from math import exp, fsum
from pathlib import Path

import g146_play as play
from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g111_graph import SOURCE
from v8_collect import digest


def menus(row, ids):
    """Ordinal disambiguates offers on the same floor. Not a full state match."""
    counts = Counter()
    out = {}
    for (act, floor, options, choice, j), ctx in zip(
        row["picks"], row["context57"], strict=True
    ):
        if j != ctx[0] or len(options) != len(ctx[-1]):
            raise ValueError("malformed choice")
        token = lambda o: name(ids[o[1]][1]) if o[0] == 17 else "skip"
        cards = tuple(map(token, options))
        key = (act, floor, cards)
        counts[key] += 1
        out[(*key, counts[key])] = (cards[choice], tuple(ctx[-1]), j)
    return out


def probabilities(z):
    w = [exp(x - max(z)) for x in z]
    total = fsum(w)
    return [x / total for x in w]


def coupled(a, b):
    """Disagreement probability when both categorical draws use the same uniform."""
    x = y = shared = 0.0
    for u, v in zip(a, b, strict=True):
        shared += max(0.0, min(x + u, y + v) - max(x, y))
        x += u
        y += v
    if abs(x - 1.0) > 1e-8 or abs(y - 1.0) > 1e-8 or min(*a, *b) < 0:
        raise ValueError("invalid probability vector")
    return max(0.0, 1.0 - shared)


def compare(a, b, ids, focus):
    c = Counter()
    by_card = defaultdict(Counter)
    for x, y in zip(a, b, strict=True):
        if (x["hero"], x["opening"]) != (y["hero"], y["opening"]):
            raise ValueError("unpaired games")
        left, right = menus(x, ids), menus(y, ids)
        both = left.keys() & right.keys()
        c.update(new=len(left), old=len(right), shared=len(both), openings=1)
        for m in sorted(both):
            ca, za, ia = left[m]
            cb, zb, ib = right[m]
            c.update(
                same_uniform=coupled(probabilities(za), probabilities(zb)),
                changed_at_other_step=int(ca != cb and za == zb and ia != ib),
                equal_logits=int(za == zb),
                same_choice=int(ca == cb),
                same_top=int(
                    max(range(len(za)), key=za.__getitem__)
                    == max(range(len(zb)), key=zb.__getitem__)
                ),
                changed_with_equal_logits=int(ca != cb and za == zb),
            )
        for group, menus_, other in (("new", left, right), ("old", right, left)):
            for m, (selected, _, _) in menus_.items():
                tag = "shared" if m in other else "unique"
                for card in sorted(set(m[2]) & focus):
                    t = by_card[card]
                    if tag == "shared":
                        t[group + "_expected"] += fsum(
                            q
                            for c, q in zip(
                                m[2], probabilities(menus_[m][1]), strict=True
                            )
                            if c == card
                        )
                    t[group + "_" + tag + "_offers"] += 1
                    t[group + "_" + tag + "_picks"] += int(card == selected)
    for t in by_card.values():
        if t["new_shared_offers"] != t["old_shared_offers"]:
            raise ValueError("different denominator")
    return {"all": dict(c), "cards": dict(by_card)}


def main():
    ids = vocab()
    cards = json.loads(SOURCE.read_text())["community"]
    keys = ["joint", "parent"]
    records = {k: play.read(k) for k in keys}
    out = {
        "source": {
            str(p): digest(p)
            for p in [
                SOURCE,
                Path(__file__).relative_to(Path.cwd()),
                Path("g146_play.py"),
                Path("g29_usage.py"),
                *(play.file(k) for k in keys),
            ]
        },
        "heroes": {
            h: compare(*(records[k][h] for k in keys), ids, set(cards[h]))
            for h in HEROES
        },
    }
    Path("results/graph146-mix.json").write_text(encode(out) + "\n")
    print([r["all"] for r in out["heroes"].values()])


if __name__ == "__main__":
    main()
