"""JoyRM 10. Only verified functional gaps have a price."""

from joyrm.braid import BraidRewardModel
from joyrm.ember import components


def verify_gap(rows):
    checked = []
    for row in rows:
        supported = (
            row["decision"] == "unsupported"
            and bool(row["missing_roles"])
            and {fight for fight, _ in row["draws"]} == {1, 2}
        )
        checked.append(
            dict(row, observed_severity=row["severity"], severity=float(supported))
        )
    return checked, float(any(row["severity"] for row in checked))


class CohortRewardModel(BraidRewardModel):
    version = "JoyRM/10"

    def evaluate(self, game):
        r = super().evaluate(game)
        if not game.get("won"):
            return r
        audit, gap = verify_gap(r["audit"])
        j, growth, repeat, cost = components(
            r["realized"],
            r["combat"],
            r["conversion"],
            r["scaling"],
            r["recurrence"],
            gap,
        )
        if not r["joy"] <= j <= 1 or not 0 <= cost <= r["gap_cost"]:
            raise ValueError("invalid gap correction")
        r.update(
            audit=audit,
            observed_gap=r["off_axis"],
            off_axis=gap,
            gap_cost=cost,
            growth_bonus=growth,
            return_bonus=repeat,
            joy=j,
            reward=0.1 + 0.9 * j * j,
        )
        return r
