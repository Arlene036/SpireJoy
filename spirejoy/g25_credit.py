"""Relay delayed utility to the root with the same continuation policy as victory."""

import numpy as np

from g22_reward import scores
from g24_batches import preference
from g24_batches import targets as archived_targets


def continuation(receipts, reference):
    """Rows contain root win, root utility, mixed win and mixed utility.

    The first half selects the original greedy line. The other half is
    uniform, including that line. A missing second decision is a point mass.
    """
    rows = []
    for parent, locations, branches in receipts:
        base = scores(parent, reference)[[0, 2]]
        mixed = base
        if locations:
            _, choices = branches[str(locations[1])]
            values = scores(choices, reference)[:, [0, 2]]
            if len(values) < 2 or not np.any((values == base).all(1)):
                raise ValueError("missing greedy continuation")
            mixed = (base + values.mean(0)) / 2
        rows.append(np.concatenate([base, mixed]))
    return np.stack(rows)


def targets(receipts, ref, slot):
    """Reuse all second-stage comparisons and the exact original win matrix."""
    if slot != 1:
        raise ValueError("only graph-selected locations are matched")
    original, later = archived_targets(receipts, ref, slot)
    _, _, w, u = continuation(receipts, ref).T
    # The mask is open even on lost paths. Their utility already includes W.
    revised = preference(w, u, np.ones_like(w))
    if not np.array_equal(revised[0], original[0]):
        raise ValueError("changed win target")
    return revised, later
