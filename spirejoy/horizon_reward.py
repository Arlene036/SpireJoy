"""A single terminal payment. The three pre-finale traces never enter actor inputs."""

from math import prod

from cascade_reward import fight as resupply
from duet_reward import linked
from reprise_reward import fight as recurrence


def engine(fight):
    """Trace productive resources. An encounter without a positive hit scores zero."""
    if not any(e[0] == "hit" and e[2] > max(e[3], 0) for _, (*_, e) in fight["events"]):
        return 0.0
    scores = (resupply(fight)[0], recurrence(fight)[0], linked(fight)[0])
    if not all(0 <= x <= 1 for x in scores):
        raise ValueError("invalid fight score")
    return 1 - prod(1 - x for x in scores)


def split(g):
    if len(g["bosses"]) != 2 or g["suffix"][-2:] != list(g["bosses"].values()):
        raise ValueError("last two fights must match terminal bosses")
    return g["suffix"][:-2], g["suffix"][-2:]


def repeated(scores):
    """A random pair of distinct encounters. One outlier cannot earn recurrence."""
    n = len(scores)
    if not all(0 <= x <= 1 for x in scores):
        raise ValueError("out-of-range evidence")
    if n < 2:
        return 0.0
    return (
        2
        * sum(i * x for i, x in enumerate(sorted(scores, reverse=True)))
        / (n * (n - 1))
    )


def bonus(won, finale, earlier):
    if type(won) is not bool or not 0 <= finale <= int(won):
        raise ValueError("inconsistent terminal target")
    return finale + 0.5 * (1 - finale) * repeated(earlier) if won else 0.0
