import numpy as np
import pytest


def test_crossed_weights_and_search():
    from g100_play import TEST as original
    from g101_play import ARMS, PAIRS, TEST, settings

    assert len(set(TEST)) == len(TEST) == 1000
    assert not set(TEST) & set(original)
    assert all(a in ARMS and b in ARMS for a, b in PAIRS)
    assert all(s >= 249100000 for s in TEST)
    for old, new in [("fixed", "trial"), ("back", "full"), ("binary", "pure")]:
        c, e = settings(old, "Silent", 0)
        d, f = settings(new, "Silent", 0)
        assert c == d and e["SPIRE_BLIND51"] == "3,4,30,110,130,150,35,4"
        assert f == dict(e, SPIRE_BLIND51="3,4,30,110,130,150,44,4")
    c, e = settings("cold", "Ironclad", 0)
    d, f = settings("reserve", "Ironclad", 0)
    assert c == d and f == dict(e, SPIRE_BLIND51="3,4,30,110,1001,150,35,4")
    for k in ("full_net", "fixed_net"):
        assert settings(k, "Ironclad", 0)[1]["SPIRE_BLIND51"].startswith("0,")
    assert (ARMS["off"].graph, ARMS["full"].graph, ARMS["boost"].graph) == (0, 1, 4)


def test_reject_unrecognized_modes():
    from g101_screen import switch

    for cfg, mode in [("3,4,30,110,130,150,35,1", 44), ("3,4,30,110,130,150,35,4", 45)]:
        with pytest.raises(ValueError):
            switch({"SPIRE_BLIND51": cfg}, mode)


def test_delayed_conversion_and_cooccurrence():
    from g101_cases import sequence
    from joyrm.realized import Play

    plays = {i: Play(i, 1, i, "", i == 2, 0) for i in range(1, 6)}
    plays[2].source = 1
    plays[2].events["gain"].append((5, ["gain", 1]))
    plays[3].events["gain"].append((7, ["gain", 1]))
    plays[3].events["draw"].append((8, ["draw", 99, 0, False]))
    a = sequence(plays, {5})
    assert a["refund_then_draw_gain_then_hit"] == 1 and not a["refund_paid_hit"]
    plays[5].funds.add(2)
    b = sequence(plays, {5})
    assert b["refund_paid_hit"] == b["refund_late_first_hit"] == 1
    plays[5].turn = 2
    c = sequence(plays, {5})
    assert c["discard_refund_turns"] == 1
    assert not c["refund_paid_hit"] and not c["refund_then_draw_gain_then_hit"]
    plays[2].source = None
    assert not sequence(plays, {5})["discard_refund_turns"]


def test_win_signal_and_out_of_stream_evaluation():
    pytest.importorskip("torch")
    from g101_report import exposure, held_stream

    y = np.zeros((4, 2, 6))
    y[:, 0, 1] = 0.2
    y[0, 1, 0] = 1
    root = {
        "hero": "Silent",
        "phase": "draft",
        "opening": 3,
        "options": 2,
        "values": y.reshape(-1, 6),
    }
    rows = [
        {"forks": {"Silent/draft": {"menus": 1, "win_diff": 1}}, "outcomes": [root]}
    ]
    assert exposure(rows)["Silent"]["fresh"]["winner_changes"] == 1
    # The lone winning observation cannot select itself when its stream is omitted.
    assert held_stream(rows)["terminal"]["won"][0] == -0.125
    rows[0]["forks"]["Silent/draft"]["win_diff"] = 0
    with pytest.raises(ValueError):
        exposure(rows)


def test_select_two_and_hold_out_one():
    from g101_validation import leave_out

    y = np.zeros((3, 2, 7))
    y[:, :, 6] = 1
    y[0, 1, 0] = 1
    y[:, 0, 2:5] = 1
    result = leave_out(y)
    assert result[0, 0] == 0  # Omitted win cannot predict itself.
    assert result[0, 2] == pytest.approx(-1 / 3)
    assert result[2, 2] == 0.5
    y[-1, 0, 6] = 0
    with pytest.raises(ValueError):
        leave_out(y)
