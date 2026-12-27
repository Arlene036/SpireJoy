"""Combat-only returns at episode end. Never inspect card IDs or player health."""

from collections import Counter


class History:
    """Beta(1,1) baseline. Only update after optimization on the given batch."""

    def __init__(self):
        self.wins = Counter()
        self.visits = Counter()

    def center(self, hero, combat):
        act, room, cleared = combat
        key = (hero, act, room)
        return int(cleared) - (self.wins[key] + 1) / (self.visits[key] + 2)

    def observe(self, episodes):
        for game, _ in episodes:
            for act, room, cleared in game["battles"]:
                key = (game["hero"], act, room)
                self.wins[key] += int(cleared)
                self.visits[key] += 1


def outcomes(g):
    rows = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    if any(type(x["cleared"]) is not bool for x in rows) or any(
        not x["cleared"] for x in rows[:-1]
    ):
        raise ValueError("incomplete combat sequence")
    return [(x["act"], x["room"], x["cleared"]) for x in rows]
