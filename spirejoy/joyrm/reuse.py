"""JoyRM 3. Require role completeness and pay for distinct successful plays.

The deck count estimate remains a descriptive output. The payment depends on
presence of complementary roles, observed outcomes and combat evidence only.
"""

from joyrm.evidence import reuse_only
from joyrm.realized import RealizedRewardModel


class ReuseRewardModel(RealizedRewardModel):
    version = "JoyRM/3"

    def evaluate(self, game):
        receipt = super().evaluate(game)
        if "won" not in game:
            return receipt
        matches = receipt["matches"]
        for profile in matches:
            # Promote the previously evaluated audit rule verbatim. With no
            # eligible partners even a superficially similar play earns zero.
            credit = reuse_only({"matches": [profile]})
            profile.update(gate=credit, credit=credit)
        # Never use support volume to select among tied explanations.
        matches.sort(key=lambda m: (-m["credit"], m["family"], m["anchor"]))
        value = matches[0]["credit"] if matches else 0.0
        c = receipt["combat"]
        j = (value + c) / 2 if c is not None else None
        receipt.update(
            credited=matches[0]["family"] if value else None,
            realized=value if c is not None else None,
            joy=j,
            reward=0.1 + 0.9 * j if game["won"] else 0.0,
        )
        return receipt
