"""Terminal evidence for the next two fights of an intervention. Never a policy feature."""

from math import isclose


def consecutive(local, won):
    """The simulator records the fraction of the next three cleared, padding a win to 1."""
    n = round(3 * local)
    if n not in range(4) or not isclose(n / 3, local, abs_tol=1e-7):
        raise ValueError("expected trial, not average across trials")
    if won not in (0, 1) or (won and n != 3):
        raise ValueError("inconsistent victory")
    return (0.0, 0.25, 1.0, 1.0)[n]


def augmented(outcome):
    """Compute the nonlinear term per sample before averaging for the PPO estimator."""
    if "streams" not in outcome:
        c = consecutive(outcome["local"], outcome["won"])
        return dict(outcome, joy=outcome["joy"] + c)
    streams = [augmented(v) for v in outcome["streams"]]
    if len(streams) not in (1, 2):
        raise ValueError("incomplete samples")
    return dict(
        outcome, streams=streams, joy=sum(v["joy"] for v in streams) / len(streams)
    )
