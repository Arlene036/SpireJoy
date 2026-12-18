from collections import Counter, defaultdict

import numpy as np
import pytest

from v932_shift import observe


def test_diagnostic_separates_directions_and_off_top_actions():
    stats = defaultdict(Counter)
    z = [[3.0, 1.0, 2.0], [1.0, 3.0, 2.0]]
    observe(stats, [17, 17, 18], z, z[0], {(0, 2): 1, (2, 1): 1, (1, 0): 1})
    assert stats["all"]["pairs"] == 3
    assert (
        stats["17_over_18"]["to_incorrect"] == stats["18_over_17"]["to_incorrect"] == 1
    )
    assert stats["challenge"]["to_correct"] == stats["17_over_17"]["improved"] == 1


def test_rank_removes_common_shift_across_menus_with_different_card_counts():
    torch = pytest.importorskip("torch")
    from v933_context import contextual_rows

    inf = float("-inf")
    rows = [
        (
            {"cls_kind": [5, 9, 9]},
            torch.tensor([6.0, 6.0, 3.0]),
            torch.tensor([3.0, 5.0, 2.0]),
        ),
        (
            {"cls_kind": [9, 5]},
            torch.tensor([2.0, 5.0, inf]),
            torch.tensor([1.0, 2.0, inf]),
        ),
        ({"cls_kind": [2, 9]}, torch.tensor([1.0, 5.0]), torch.tensor([1.0, 2.0])),
        ({"cls_kind": [5, 5]}, torch.tensor([1.0, 5.0]), torch.tensor([1.0, 2.0])),
    ]
    projected, count = contextual_rows(rows)
    assert count == 2
    for _, z, ref in projected[:2]:
        torch.testing.assert_close(z - z.mean(), ref - ref.mean())
    for row, original in zip(projected[2:], rows[2:], strict=True):
        torch.testing.assert_close(row[1], original[1])
    assert len(projected[1][1]) == 2
    with pytest.raises(ValueError):
        contextual_rows([({"cls_kind": [5, 9]}, *rows[0][1:])])


def test_rank_is_symmetric_and_retains_context_and_within_kind_order():
    torch = pytest.importorskip("torch")
    from v933_context import contextual_rows

    x = torch.tensor([[1.0, 3.0, 5.0], [2.0, -2.0, -5.0]], requires_grad=True)
    ref = torch.zeros(3)
    items = [({"cls_kind": [1, 1, 2]}, v, ref) for v in x]
    out, n = contextual_rows(items)
    assert n == 2
    y = torch.stack([v for _, v, _ in out])
    torch.testing.assert_close(y[:, 1] - y[:, 0], x[:, 1] - x[:, 0])
    torch.testing.assert_close(y[:, 2] - y[:, :2].mean(1), torch.tensor([4.0, -4.0]))
    rev, _ = contextual_rows(
        [({"cls_kind": [10, 20, 20]}, v.flip(0), ref) for v in x.flip(0)]
    )
    torch.testing.assert_close(y, torch.stack([v for _, v, _ in rev]).flip((0, 1)))
    (y[0, 2] - y[0, 0]).backward()
    torch.testing.assert_close(x.grad[:, 2], torch.tensor([0.5, -0.5]))


def test_rank_is_blind_to_shared_kind_shift_even_across_chunks(monkeypatch):
    torch = pytest.importorskip("torch")
    import v9_train
    from v929_weight import weighted_pairs

    model = torch.nn.Linear(2, 1, bias=False, dtype=torch.double)
    with torch.no_grad():
        model.weight.zero_()

    def forward(model, chunk, *args, **kwargs):
        value = model(
            torch.tensor([[1.0, r["sign"]] for r in chunk], dtype=torch.double)
        )
        z = torch.cat([value, -value], 1)
        return z, None, torch.zeros_like(z)

    monkeypatch.setattr(v9_train, "checked_forward", forward)
    monkeypatch.setattr(v9_train, "chunks", lambda rows: ([r] for r in rows))
    grid = np.ones((8, 2, 2))
    grid[:, :, 1] = [0.9, 0.1]
    menu = []
    for role in v9_train.ROLES:
        for sign, part in [(1, grid), (-1, grid[:, ::-1])]:
            row = {"sign": sign, "logits": [0.0, 0.0], "cls_kind": [9, 2]}
            menu.append((role, row, part))
    settings = {
        "fix_spread": True,
        "focus_top": True,
        "weighted": True,
        "select_pairs": weighted_pairs,
    }
    grads, stats = v9_train.ranking(model, menu, 0.8, center_kinds=True, **settings)
    assert stats["pairs"] == 4 and stats["loss"] == pytest.approx(np.log(2))
    assert (
        grads["weight"][0, 0].item() == pytest.approx(0)
        and grads["weight"][0, 1].item() < 0
    )
    assert all(stats[r + "_centered"] == 2 for r in v9_train.ROLES)
    with torch.no_grad():
        model.weight[0, 0].fill_(3.0)
    _, shifted = v9_train.ranking(model, menu, 0.8, center_kinds=True, **settings)
    _, raw = v9_train.ranking(model, menu, 0.8, **settings)
    assert (
        shifted["loss"] == pytest.approx(stats["loss"])
        and raw["loss"] > shifted["loss"]
    )
