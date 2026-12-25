"""Terminal, outcome-blind mechanics score for cold starts. No learned parameters."""

from collections import Counter
from statistics import mean

from v9_score import raw


class ScratchJoy:
    version = "scratch-joy/1"

    @staticmethod
    def fight(b):
        # A player can lose in the first fight. Reconstruct productive actions
        # from the entire encounter but reward only an eight-turn window.
        path = raw(b, k=8, detail=True)
        by_turn = Counter()
        active = Counter()
        seen = set()
        for outcome, play, amount in path["ledger"]:
            turn, _, _, event = b["events"][outcome][1]
            if event[0] == "hit":
                by_turn[turn] += amount
            if play not in seen:
                seen.add(play)
                active[path["nodes"][play]] += 1
        axes = {
            "burst": min(1.0, max(by_turn.values(), default=0) / 60),
            "chain": min(1.0, path["link"] / 3),
            "flow": min(1.0, sum(path["extra"]) / 4),
            "reuse": min(1.0, sum(n > 1 for n in active.values()) / 4),
        }
        if not any(by_turn.values()):
            # Defensive loops alone cannot earn infinite rewards.
            return {k: 0.0 for k in axes}
        return axes

    def evaluate(self, fights):
        evidence = [self.fight(b) for b in fights]
        axes = {
            k: mean(row[k] for row in evidence) if evidence else 0.0
            for k in ("burst", "chain", "flow", "reuse")
        }
        joy = (
            0.35 * axes["burst"]
            + 0.3 * axes["chain"]
            + 0.2 * axes["flow"]
            + 0.15 * axes["reuse"]
        )
        return {"joy": joy, "axes": axes, "fights": len(evidence)}


def reward(phase, won, joy):
    if not 0 <= joy <= 1:
        raise ValueError("invalid joy")
    if phase == "pretrain":
        return joy
    if phase == "joint":
        return 0.5 * int(won) + 0.5 * joy
    if phase == "win":
        return float(won)
    raise ValueError("unknown phase")
