"""Regression checks for search attribution, isolation, and generalization."""

import pytest


def test_search_loss_only_reaches_student_and_legal_actions():
    torch = pytest.importorskip("torch")
    from g77_policy import imitate

    raw = torch.tensor([[0.0, 0.0, 100.0]], requires_grad=True)
    prior = torch.tensor([[1.0, -1.0, 150.0]], requires_grad=True)
    legal = torch.tensor([[True, True, False]])
    divergence = imitate(raw, prior, legal)
    divergence.sum().backward()
    assert prior.grad is None
    assert raw.grad[0, 0] < 0 < raw.grad[0, 1]
    assert raw.grad[0, 2] == 0
    assert torch.allclose(imitate(prior, prior, legal), torch.zeros(1), atol=1e-7)
    assert torch.allclose(
        imitate(raw.flip(1), prior.flip(1), legal.flip(1)), divergence
    )


def test_choice_among_plays_versus_family():
    torch = pytest.importorskip("torch")
    from g77_policy import imitate
    from g77_search import coarse_kl

    t = torch.tensor([[0.6, 0.2, 0.2]])
    kinds = torch.tensor([[1, 2, 3]])
    reverse = torch.tensor([[0.2, 0.6, 0.2]])
    assert coarse_kl(t, reverse, kinds).item() == pytest.approx(0)
    assert imitate(reverse.log(), t.log(), kinds > 0).item() > 0.1
    end = torch.tensor([[0.3, 0.1, 0.6]])
    assert coarse_kl(t, end, kinds).item() == pytest.approx(
        imitate(end.log(), t.log(), kinds > 0).item()
    )


def test_no_same_stream_selection_bias():
    from g77_fork import contrasts

    # The better first action in one pair loses on both unseen streams.
    r = {
        "m": 2,
        "logits": [0.0, 0.0],
        "bonus": [0.0, 0.0],
        "values": [[i, 0.0, 0] for i in [1, 0, 1, 0, 0, 1, 0, 1]],
    }
    d, _, same, _ = contrasts(r)
    assert d["fight"][0] == pytest.approx(-0.5)
    assert d["oracle"][0] == pytest.approx(0)
    assert same == 0


def test_raw_ablation_does_not_change_checkpoint_or_graph():
    from g76_play import TEST as old
    from g77_panel import COUNT, START
    from g77_play import ARMS, TEST, settings

    assert len(set(TEST)) == 1000
    assert not set(TEST).intersection(old + list(range(START, START + COUNT)))
    for raw, standard in [("control", "strict"), ("naked", "full")]:
        assert ARMS[raw] == ARMS[standard]
        c, e = settings(raw, "Silent", TEST[0])
        d, f = settings(standard, "Silent", TEST[0])
        assert c == d and f.pop("SPIRE_BLIND51")
        assert e == f


def test_combat_temperature_leaves_graph_draft_and_route_untouched():
    from g77_play import TEST
    from g77_runtime import settings

    for actor, reference in [("cold", "full"), ("sharpen", "strict")]:
        cmd, env = settings(actor, "Ironclad", TEST[0])
        baseline, base_env = settings(reference, "Ironclad", TEST[0])
        assert list(map(float, env.pop("SPIRE_FAMILIES60").split(","))) == [
            0.3,
            1.0,
            1.0,
        ]
        assert list(
            map(float, base_env.pop("SPIRE_FAMILIES60", "1,1,1").split(","))
        ) == [1.0, 1.0, 1.0]
        assert baseline == cmd and base_env == env
