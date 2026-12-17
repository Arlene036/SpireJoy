import pytest


def test_hotter_logits_exclude_parent_combat_shop_and_padding():
    torch = pytest.importorskip("torch")
    from v9_train import behavior_logits

    batch = [
        {"suffix": s, "is_combat": c, "dtype": d}
        for s, c, d in [
            (False, False, 10),
            (True, True, 1),
            (True, False, 14),
            (True, False, 10),
        ]
    ]
    z = torch.tensor([[0.0, 4.0, -torch.inf]] * 4, requires_grad=True)
    old = z.detach().clone()
    now, ref, count = behavior_logits(batch, z, old, 4.0)
    assert count == 1
    assert torch.equal(now, ref)
    assert torch.equal(now[:3], old[:3])
    assert now[-1, 1] == 1 and torch.isneginf(now[-1, 2])
    now[:, 1].sum().backward()
    torch.testing.assert_close(z.grad[:, 1], torch.tensor([1.0, 1.0, 1.0, 0.25]))


def test_suffix_cannot_change_before_its_first_menu():
    pytest.importorskip("torch")
    from v96_run import compare

    x = {
        "fork": [2, 1, 3, 0, 4],
        "picks": [[1, 5, [[17, 45], [18, 0]], 1, 10]],
        "won": True,
    }
    y = dict(x, explore=[4, [1, 1]], picks=[[1, 5, [[17, 45], [18, 0]], 0, 15]])
    assert compare(x, y)["first_changed"] == 1
    with pytest.raises(ValueError, match="first reward"):
        compare(x, dict(y, picks=[[1, 7, [], 0, 15]]))
    with pytest.raises(ValueError, match="coverage"):
        compare(x, dict(y, explore=[4, [2, 1]]))
    x = dict(x, picks=[], bosses={}, deck=[], removals=0, floor=13, counts=[5, 21])
    with pytest.raises(ValueError, match="unheated"):
        compare(x, dict(x, explore=[4, [0, 0]], won=False))


def test_prefix_ends_on_first_autonomous_menu_and_handles_offsets():
    pytest.importorskip("torch")
    import numpy as np

    from v96_audit import prefix

    states = np.arange(12).reshape(4, 3)
    a = {"start": 0, "picks": [[1]], "end": 3}
    b = {"start": 1, "picks": [[2]], "end": 4}
    other = np.vstack((states[0], states))
    other[3, 1] = 500
    assert prefix(a, b, states, other) == 2
    other[2, 1] = 700
    with pytest.raises(ValueError, match="state changed"):
        prefix(a, b, states, other)


def test_card_report_counts_menus_and_observed_choices_separately():
    pytest.importorskip("torch")
    from collections import Counter, defaultdict

    from v96_choices import observe

    vocab = {2: ("x", "EXAMPLE_CARD")}
    offers = [(17, 2), (17, 2), (18, 0)]
    counts = defaultdict(Counter)
    observe(counts, offers, 2, vocab, "suffix", True)
    observe(counts, offers, 1, vocab, "suffix", False)
    assert counts["EXAMPLE"] == {
        "suffix_offered": 2,
        "suffix_chosen": 1,
        "suffix_in_winning_runs": 0,
    }
