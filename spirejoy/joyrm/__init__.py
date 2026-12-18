"""JoyRM/1. Frozen terminal judge. No policy, learning library or environment required."""

import json
from collections import Counter
from math import prod, sqrt
from pathlib import Path

MODEL = Path(__file__).with_name("model.json")

# Each tuple describes complementary functions and soft half-capacities.
# One copy cannot be the source and its own payoff.
RECIPES = {
    "discard_returns": {"on_discard": 1, "discard": 2, "draw": 2},
    "skill_reuse": {"skill_reuse": 1, "discard": 3, "draw": 3, "skill": 4, "energy": 1},
    "draw_trigger": {"draw_payload": 1, "draw": 3},
    "turnover": {"energy": 1, "draw": 3, "spender": 1},
    "repeat_plays": {"play_payoff": 1, "free": 2, "draw": 2},
    "burn_engine": {"burn_payoff": 1, "burn": 2},
    "scaling_hits": {"strength": 1, "multihit": 2},
    "attack_chain": {"attack_copy": 1, "rapid_attack": 2, "draw": 2},
    "tokens": {"token_payoff": 1, "token": 2},
    "hit_trigger": {"hit_payload": 1, "rapid_attack|token": 2},
    "guard_engine": {"guard_payoff": 1, "guard": 3},
}


def structure(cards, recipes):
    """Count distinct partners for each possible anchor, independent of gameplay."""
    result = {}
    for name, recipe in recipes.items():
        anchor, *needs = recipe
        best = 0.0
        details = None
        for key, tags in cards:
            if anchor not in tags:
                continue
            partners = {
                r: [
                    i
                    for i, (other, ts) in enumerate(cards)
                    if other != key and ts.intersection(r.split("|"))
                ]
                for r in needs
            }
            count = {k: len(v) for k, v in partners.items()}
            count[anchor] = sum(anchor in x for _, x in cards)
            # A half-capacity gives 0.5. Saturation makes extra copies less valuable.
            support = {r: 1 - 2 ** (-count[r] / target) for r, target in recipe.items()}
            support[anchor] = (
                1.0  # Presence suffices. Duplicate engine copies get no bonus.
            )
            score = prod(support.values()) ** (1 / len(recipe))
            # Weakest required input limits an otherwise impressive build.
            score = sqrt(score * min(support.values()))
            rank = (score, sum(bool(v) for v in count.values()), sum(support.values()))
            if details is None or rank > best:
                best = rank
                details = {
                    "score": score,
                    "anchor": key,
                    "supply": count,
                    "partners": {
                        r: dict(Counter(cards[i][0] for i in ids))
                        for r, ids in partners.items()
                    },
                    "missing": [r for r, n in count.items() if not n],
                    "weakest": min(support, key=support.get),
                }
        if details is not None:
            result[name] = details
    return dict(sorted(result.items(), key=lambda p: (-p[1]["score"], p[0])))


def execution(boss):
    """Score productive resource edges. Identity and numerical damage never multiply credit."""
    from v9_score import raw

    events = boss["events"]
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    edges = {}
    damage = 0
    stopped = set()
    hits = set()
    for i, (t, _, _, a) in events:
        if a[0] == "enemy":
            stopped.add(t)
        elif a[0] == "hit":
            if t and t not in stopped:
                hits.add(i)
            damage += max(0, a[2] - max(0, a[3]))
        elif a[0] == "play" and t and t not in stopped:
            edges[i] = set()
            for p in graph["parents"][i]:
                if p not in edges or events[p][1][0] != t:
                    continue
                edges[i].update(edges[p])
                source = events[p][1][3]
                if source[1] != a[1]:
                    edges[i].add((source[2], a[2]))
    linked = 0
    turns = set()
    relations = Counter()
    for i, node, n in graph["ledger"]:
        t, _, _, a = events[i][1]
        links = edges.get(node)
        if not links or i not in hits or a[0] != "hit" or events[node][1][0] != t:
            continue
        linked += n
        turns.add(t)
        for pair in links:
            relations[pair] += n / len(links)
    if not 0 <= linked <= damage:
        raise ValueError("invalid attributed damage")
    # Repeated use matters. A lethal opening can also score without stalling.
    fraction = linked / damage if damage else 0.0
    return {
        "score": sqrt(fraction) * (0.75 + 0.25 * min(1, len(turns) / 2)),
        "effective_damage": damage,
        "linked_damage": linked,
        "productive_turns": len(turns),
        "links": [
            [a, b, round(v, 3)]
            for (a, b), v in sorted(relations.items(), key=lambda p: (-p[1], p[0]))
        ],
    }


class RewardModel:
    def __init__(self, model=MODEL):
        data = json.loads(Path(model).read_text())
        if data["schema"] != "JoyRM/1" or data["lane"] != "v0.111.0":
            raise ValueError("unrecognized model")
        self.catalog = data["catalog"]
        self.recipes = {}
        for name, recipe in data["recipes"].items():
            anchor = data["anchors"][name]
            self.recipes[name] = {anchor: recipe[anchor], **recipe}
            if anchor != next(iter(RECIPES[name])):
                raise ValueError("wrong anchor")
        if self.recipes != RECIPES:
            raise ValueError("incompatible rule set")

    def build(self, deck):
        if not isinstance(deck, list) or not deck:
            raise ValueError("expected a nonempty terminal deck")
        cards = []
        unknown = []
        for entry in deck:
            key, upgrade = (entry, False) if isinstance(entry, str) else entry
            if not isinstance(key, str) or type(upgrade) is not bool:
                raise ValueError("invalid card")
            if key not in self.catalog:
                unknown.append(key)
                continue
            cards.append((key, frozenset(self.catalog[key][int(upgrade)])))
        if unknown:
            raise ValueError(f"unrecognized cards: {sorted(set(unknown))}")
        profiles = structure(
            sorted(cards, key=lambda x: (x[0], sorted(x[1]))), self.recipes
        )
        best = next(iter(profiles), None)
        score = profiles[best]["score"] if profiles else 0.0
        return {
            "build": score,
            "strongest": best if score else None,
            "profiles": profiles,
        }

    def evaluate(self, game):
        sheet = self.build(game["deck"])
        if "won" not in game and "bosses" not in game:
            return sheet
        if type(game.get("won")) is not bool:
            raise ValueError("terminal win flag required")
        bosses = game.get("bosses", {})
        if game["won"] and len(bosses) != 2:
            raise ValueError("two terminal boss encounters required for wins")
        fights = [execution(b) for b in bosses.values()]
        if any(x["effective_damage"] <= 0 for x in fights) and game["won"]:
            raise ValueError("missing terminal damage")
        play = sum(x["score"] for x in fights) / len(fights) if fights else None
        joy = (sheet["build"] + play) / 2 if play is not None else None
        reward = 0.1 + 0.9 * joy if game["won"] else 0.0
        return {**sheet, "combat": play, "fights": fights, "joy": joy, "reward": reward}

    def __call__(self, game):
        if type(game.get("won")) is not bool:
            raise ValueError("a deck alone cannot yield a payout")
        return self.evaluate(game)["reward"]
