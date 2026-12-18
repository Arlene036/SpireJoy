"""Checks for the exploration experiment and the frozen score ablations."""

import math

import pytest

import joy17_report
from joy17_credit import payment, removal
from joy17_factor import best, paired
from joy17_fit import terms


def test_legal_entropy_and_zero_advantage():
    torch = pytest.importorskip("torch")
    z = torch.tensor([[2.0, 0.0, -1e7], [0.0, -1e7, -1e7]], requires_grad=True)
    batch = {
        "old": z.detach().log_softmax(1),
        "action": torch.tensor([1, 0]),
        "adv": torch.tensor([[0.0, 1.0], [0.0, 2.0]]),
        "weight": torch.tensor([0.25, 0.75]),
    }
    p = 1 / (1 + math.exp(-2))
    x = terms(z, batch, 0)
    assert x.detach().tolist() == pytest.approx(
        [0.0, 0.0, -0.25 * (p * math.log(p) + (1 - p) * math.log(1 - p))]
    )
    assert terms(z, batch, 1)[0].item() == pytest.approx(1.75)
    (-x[2]).backward()
    assert z.grad[0, 0] > 0 and z.grad[0, 1] < 0
    assert z.grad[0, 2] == 0 and (z.grad[1] == 0).all()


def test_bonus_knockout_retains_noncycle_burn():
    styles = {"exhaust_cycle": 0.8, "burst": 0.6, "poison": 0.2}
    q = {"general": 0.4, "styles": styles, "reward": payment(0.4, styles)}
    assert removal(q, "poison") == 0
    assert removal(q, "exhaust_cycle", 0.65) == pytest.approx(
        q["reward"] - payment(0.4, {"direct": 0.65})
    )
    assert removal(q, "exhaust_cycle", 0.3) == pytest.approx(
        q["reward"] - payment(0.4, {"burst": 0.6})
    )
    assert styles["exhaust_cycle"] == 0.8
    with pytest.raises(ValueError):
        removal(q, "burst", 0.9)


def test_tied_menu_and_changed_opportunity():
    table = {(t, i): 0 for t in (12, 13) for i in range(4)}
    table[12, 2] = table[13, 1] = 1
    assert best(table, [12, 13]) == {1, 2}
    assert best(table, [12]) == {2}
    a = {"won": False, "picks": [[1, 3, [[17, 5], [18, 0]], 0, 41]], "deck": []}
    b = dict(a, won=True, picks=[[1, 3, [[17, 5], [18, 0]], 1, 40]])
    assert paired(a, b)["different_next_choice"] == 1
    assert paired(a, b)["gained"] == 1
    b["picks"][0][2][0][1] = 6
    assert paired(a, b)["same_next_menu"] == 0
    assert paired(a, b)["different_next_choice"] == 0


def test_bootstrap_keeps_same_opening_across_heroes(monkeypatch):
    monkeypatch.setattr(joy17_report, "PANELS", {"dev": [0, 1], "fresh": [2, 3]})
    rows = {}
    for panel in joy17_report.PANELS:
        for k in joy17_report.ALL:
            for h in ("x", "y"):
                t = int((k == "joy17") == (h == "x"))
                rows[panel, k, h] = [(1, t, 0.25), (1, 1 - t, 0.25)]
    report = joy17_report.paired(rows, ["x", "y"])
    assert report["joy17_win17"]["share"] == [0, 0, 0]
    assert "reward" not in report["joy17_binary"]
    assert report["joy17_win17"]["reward"] == [0, 0, 0]


def test_report_has_both_choices(tmp_path, monkeypatch):
    monkeypatch.setattr(joy17_report, "ROOT", tmp_path)
    joy17_report.render({"examples": {}})
    page = (tmp_path / "rewards.html").read_text()
    assert 'value="joy17"' in page and 'value="win17"' in page
    assert "__DATA__" not in page


def test_repeat_needs_same_instance_extra_draw_and_live_path():
    from joy17_loop import repeat_count

    def play(when, uid, t, extra=True):
        return {
            "first": when,
            "draw": when + 2,
            "play": when + 3,
            "uid": uid,
            "turn": t,
            "extra": extra,
        }

    first = play(1, 8, 3)
    repeat = play(5, 8, 5)
    different = play(6, 9, 5)
    slow = play(9, 8, 6)
    base = play(10, 8, 4, False)
    choices = [first, repeat, different, slow, base]
    assert repeat_count(choices, [first, repeat], 0) == 2
    assert repeat_count(choices, [first, repeat], 1) == 1
    assert repeat_count(choices, [first, slow, different, base], 0) == 1
    assert repeat_count([first, first], [first, first], 0) == 1
    assert repeat_count(choices, [], 0) == 0


def test_held_sample_resamples_whole_openings():
    import numpy as np

    from joy17_transfer import intervals

    values = {
        "a": {"menus": 2, "test": np.array([1, 1, 0.2])},
        "b": {"menus": 1, "test": np.array([-1, 0, -0.1])},
    }
    r = intervals(values)
    assert r["openings"] == 2
    assert r["against_parent"]["test"]["payment"] == pytest.approx([0.1 / 3, -0.1, 0.1])
    assert r["against_parent"]["test"]["games"] == [0.0, -1.0, 0.5]
