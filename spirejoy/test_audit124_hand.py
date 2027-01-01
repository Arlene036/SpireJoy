"""Controls for the evaluation-only play-now versus defer intervention."""

import numpy as np
import pytest

from audit124_hand import REPS, bank, measure, options


def fixture():
    n = 4
    y = np.zeros((REPS, n, len(bank.FIELDS)))
    y[:, :, bank.FIELDS.index("matched")] = 1
    y[:, 0, bank.FIELDS.index("clear")] = 1
    y[: REPS // 2, 2, bank.FIELDS.index("clear")] = 1
    ids = np.zeros((6, 18), dtype=int)
    ids[:, 17] = [0, 0, 42, 1, 42, 42]
    return {
        "results": y,
        "cat": ids,
        "cls_tok": [2, 3, 4, 5],
        "cls_kind": [1, 2, 2, 4],
        "logits": np.array([0.2, 0.1, 0.6, 0.3]),
    }


def test_pair_uses_pre_action_logits_even_when_another_target_won_more():
    row = fixture()
    words = {42: ("card", "X_CARD"), 1: ("card", "Y")}
    target = options(row, words, "X")
    assert target.tolist() == [0, 2]
    n, top, stats = measure(row, target)
    assert n == 4 and top == 1 and stats[:, 0].tolist() == [0.5, 0.0]
    row["logits"][1] = 0.8
    assert measure(row, target)[1] == 0


def test_rejects_unmatched_or_incomplete_forks():
    row = fixture()
    for indices in (np.array([], dtype=int), np.arange(4)):
        with pytest.raises(ValueError, match="no comparison"):
            measure(row, indices)
    row["results"][0, 0, bank.FIELDS.index("matched")] = 0
    with pytest.raises(ValueError, match="unmatched encounter"):
        measure(row, np.array([2]))
    row["results"] = row["results"][1:]
    with pytest.raises(ValueError, match="unmatched encounter"):
        measure(row, np.array([2]))
