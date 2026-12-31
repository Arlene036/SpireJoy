"""Check the local signal, split and fixed-menu comparisons without a deployed policy."""

import numpy as np
import pytest

from g108_draft import eligible, summary
from g108_play import CELLS, TEST, settings


def test_shared_search_and_new_starts():
    assert len(TEST) == len(set(TEST)) == 1000
    assert min(TEST) > 263900000
    vals = []
    for k in CELLS:
        _, e = settings(k, "Silent", TEST[0], False)
        vals.append(e["SPIRE_BLIND51"])
        assert "SPIRE_PREFIX62" not in e
        _, n = settings(k + "_net", "Silent", TEST[0], False)
        assert n["SPIRE_BLIND51"].startswith("0,")
    assert len(set(vals)) == 1 and vals[0].endswith(",35,4")


def test_detached_advantage_and_legal_mask():
    torch = pytest.importorskip("torch")
    from g108_train import auxiliary

    raw = torch.zeros(3, 3, requires_grad=True)
    pred = torch.zeros(3, 4, requires_grad=True)
    m = torch.tensor([[True, True, False]] * 3)
    y = torch.tensor([[0.0, 1, 1, 1], [1.0, 0, 0, 0], [1.0, 1, 1, 1]])
    a = torch.tensor([0, 1, 0])
    clear, links, actor, w = auxiliary(raw, m, pred, y, a, False)
    assert w[2] == w[1] > w[0] and links == 0 and not w.requires_grad
    clear.backward()
    assert not pred.grad[:, 1:].any()
    pred.grad = None
    clear, links, actor, w = auxiliary(raw, m, pred, y, a, True)
    assert w[2] > w[1] and w.mean().item() == pytest.approx(1)
    actor.backward()
    assert pred.grad is None and not raw.grad[:, 2].any()
    assert raw.grad[2, 0] < raw.grad[0, 0] < 0
    (clear + links).backward()
    assert pred.grad[:, 1:].abs().min() > 0
    with pytest.raises(ValueError, match="illegal"):
        auxiliary(raw, m, pred, y, torch.tensor([2, 1, 0]), False)


def test_prediction_population():
    pytest.importorskip("torch")
    from g108_prediction import episodes, scores

    meta = {"hero": "Silent", "tags": [[i, 2, "elite", 1, 23] for i in range(2)]}
    assert len(episodes(meta, {23: [1, 0, 0, 0]})) == 1
    assert not episodes(meta, {23: None})
    with pytest.raises(ValueError):
        episodes(meta, {23: [0, 0, 0, 0]})
    good = [[1, 0, 1, 0]] * 4
    bad = [good[0]] + [[0, 0, 0, 0]] * 3
    p = scores([[bad, good], [good]])
    assert p["pooled"]["decisions"] == 3
    assert p["entry"]["clear"]["local"]["mse"] == 0.5
    assert p["exit"]["clear"]["local"]["mse"] == 0
    assert "local" not in p["entry"]["reuse"]


def test_second_act_panel_ignores_pick_and_excludes_caps():
    cards = [[17, 1], [17, 2], [18, 0]]
    r = {"picks": [[1, 8, cards, 1, 8], [2, 21, cards, 0, 18], [2, 25, cards, 2, 45]]}
    assert eligible(r) == 18
    r["picks"][1][3] = 2
    assert eligible(r) == 18
    y = np.zeros((3, 3, 7))
    y[:, :, -1] = 1
    y[:, 1, 4] = 1
    xs = [{"returns": y, "n_classes": 3}, {"returns": np.zeros_like(y), "n_classes": 3}]
    p = {
        "off": [np.array([0.8, 0.1, 0.1])] * 2,
        "full": [np.array([0.1, 0.8, 0.1])] * 2,
    }
    p["boost"] = p["full"]
    out = summary(xs, p)
    assert out["censored"] == 1 and out["different_clear3"] == 1
    assert out["full-off"]["effect"]["clear3"][0] == pytest.approx(0.7)
    assert out["full-off"]["flipped_top"]["clear3"][0] == 1
    assert out["boost-full"]["flipped_top"] is None


def test_ceiling_is_a_scenario_not_a_reward():
    from g108_ceiling import required

    assert required([0.3, 0.5], 2) == pytest.approx(1)
    assert required([0.3, 0.5], 1) > 1
    assert required([0.3, 0.5], 6) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        required([], 2)


def test_panel_distinguishes_heroes_with_the_same_opening():
    from g108_draft import menu_path

    a, b = (menu_path(("draft", h, 123, 2, 10, [])) for h in ("Ironclad", "Silent"))
    assert a != b


def test_choice_is_evaluated_on_unseen_stream():
    from g108_signal import leave_one_out

    y = np.zeros((3, 2, 7))
    y[:, :, 6] = 1
    y[:2, 0, 2] = 1
    y[2, 1, 2] = 1
    # Two tied training pairs give no gain. The third picks 0 but 1 wins.
    d = leave_one_out(y)
    assert d[0, 2] == 0
    assert d[1, 2] == pytest.approx(-0.5 / 3)
    with pytest.raises(ValueError):
        leave_one_out(y[:2])
