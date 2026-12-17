"""A frozen preference over five measurable aspects of simulated combat."""

from dataclasses import dataclass
from math import isfinite

from video_rules import AXES, blend, encounter, profile

DIMENSIONS = (*AXES, "opening", "sustain")


def evidence(game):
    """Only wins have a conditional profile. Missing winning fights are errors."""
    if type(game["won"]) is not bool:
        raise ValueError("expected boolean outcome")
    if not game["won"]:
        return None
    if len(game["bosses"]) != 2:
        raise ValueError("expected two boss records")
    rows = [encounter(b) for b in game["bosses"].values()]
    x = profile(rows)
    for k in DIMENSIONS[3:]:
        a, b = sorted(r[k] for r in rows)
        x[k] = 0.35 * a + 0.65 * b
    # Observation diagnostics stay outside the taste vector.
    total = sum(r["total"] for r in rows)
    return {
        "vector": x,
        "base": blend(x),
        "traced_fraction": sum(r["traced"] for r in rows) / total,
        "unknown_fraction": sum(r["unattributed"] for r in rows) / total,
    }


@dataclass(frozen=True)
class Taste:
    """One fixed vector per run of training. No learned or item-specific weight."""

    burst: float = 0.0
    chain: float = 0.0
    reuse: float = 0.0
    opening: float = 0.0
    sustain: float = 0.0

    @property
    def weights(self):
        return (self.burst, self.chain, self.reuse, self.opening, self.sustain)

    def __post_init__(self):
        if not all(
            type(w) in (float, int) and isfinite(w) and 0 <= w <= 1
            for w in self.weights
        ):
            raise ValueError("taste weights must lie in [0,1]")

    def score(self, vector):
        if set(vector) != set(DIMENSIONS) or not all(
            0 <= v <= 1 for v in vector.values()
        ):
            raise ValueError("five complete dimensions required")
        base = blend(vector)
        total = sum(self.weights)
        if not total:
            return base
        focus = (
            sum(w * vector[k] for w, k in zip(self.weights, DIMENSIONS, strict=True))
            / total
        )
        return 0.5 * (base + focus)

    def target(self, game):
        """Return J=W*S. The learner mixes W and J separately, exactly once."""
        row = evidence(game)
        return self.score(row["vector"]) if row else 0.0
