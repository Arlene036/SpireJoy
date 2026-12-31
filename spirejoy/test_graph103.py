from copy import deepcopy

import numpy as np
import pytest

from joyrm.paired103 import score, summaries


def axes(v):
    return dict.fromkeys(["burst", "chain", "flow", "reuse"], v)


def test_single_burst_and_unsupported_pairs():
    assert summaries([])["full"] == 0
    assert summaries([axes(1)])["full"] == pytest.approx(0.25)
    assert summaries([axes(1), axes(0), axes(1)])["peak"] == pytest.approx(1 / 6)
    a, b = axes(0), axes(0)
    a["burst"] = 1
    b["chain"] = 1
    tail = summaries([a, b])
    assert tail["full"] == pytest.approx(0.25 * tail["old"])
    assert summaries([axes(1)] * 2)["full"] == pytest.approx(1)


def test_early_spike_and_late_recovery():
    rows = [axes(1), axes(1), axes(0), axes(0)]
    a, b = summaries(rows), summaries(rows[::-1])
    assert a["old"] == b["old"] == pytest.approx(0.5)
    assert a["full"] == pytest.approx(0.125)
    assert a["peak"] == b["peak"] == b["full"] == pytest.approx(0.875)
    assert summaries([axes(0.25), axes(1)])["full"] == pytest.approx(
        0.25 * 0.625 + 0.75 * 0.5
    )


@pytest.mark.parametrize(
    "bad", [{}, axes(-0.1), axes(1.3), axes(float("nan")), dict(axes(0), bonus=1)]
)
def test_unknown_inputs(bad):
    with pytest.raises(ValueError):
        summaries([bad])


def test_score_is_independent_of_outcome_and_names(monkeypatch):
    import joyrm.paired103 as mod

    monkeypatch.setattr(mod, "baseline", lambda g: {"won": int(g["won"])})
    monkeypatch.setattr(mod, "battles", lambda g: [axes(0.5), axes(1)])
    g = {"won": False, "hp": 1, "size": 10, "name": "a"}
    a = score(g, full=True, variant="full")
    b = score(dict(g, won=True, hp=88, size=40, name="b"), full=True, variant="full")
    assert a["won"] != b["won"] and a["joy"] == b["joy"]
    with pytest.raises(ValueError):
        score(g, full=False, variant="full")
    with pytest.raises(ValueError):
        score(g, full=True, variant="unexpected")


def test_leave_out_and_tie_handling():
    from g103_counter import cost

    y = np.zeros((3, 2, 9))
    y[:, :, 6] = 1
    y[:, 0, 1] = 1
    y[:, 1, 7] = 1
    y[:, 1, 2] = 1
    v, flips = cost(y)
    assert v[0, 2] == -0.5 and v[1, 2] == 0.5 and v[2, 2] == 0
    assert flips[1] == 1 and flips[2] == 0
    y[0, :, 7] = [1, 0]
    assert cost(y)[0][1, 2] == pytest.approx(1 / 6)
    y[0, 1, 6] = 0
    with pytest.raises(ValueError):
        cost(y)


def test_suppression_and_all_legals():
    pytest.importorskip("torch")
    from g65_ppo import training_rows
    from g103_train import compare

    def arm(v):
        return {
            "won": v,
            "old": 0.1,
            "full": v,
            "peak": v,
            "joy": v,
            "streams": [{"won": v, "old": 0.1, "full": v, "peak": v, "joy": v}],
        }

    row = {
        "dtype": 10,
        "n_classes": 2,
        "is_combat": False,
        "branches": [arm(1), arm(0)],
    }
    data = [({"won": 1, "joy": 0.8, "full": 0.8, "hero": "hero"}, [row])]
    initial = deepcopy(data)
    a, seq = training_rows(data, "full", True)[0]
    assert a["won"] == 0 and a["joy"] == 0.8 and seq[0]["branches"][0]["won"] == 0
    assert training_rows(data, "full", False) == initial == data
    assert compare(data, "full")["hero/build"]["rollouts"] == 2
    row["branches"][0]["streams"][0]["joy"] = 0
    with pytest.raises(ValueError):
        compare(data, "full")
    row["branches"].pop()
    with pytest.raises(ValueError):
        compare(data, "full")


def test_eval_openings():
    from g102_schedule import TEST as prior
    from g103_play import TEST

    assert len(TEST) == len(set(TEST)) == 1000
    assert set(TEST).isdisjoint(prior)


def test_distinguish_sampled_wins_and_restored_wins():
    from g103_late import summarize

    row = {
        "hero": "Ironclad",
        "options": 2,
        "opening": 1,
        "chosen": 1,
        "at": 10,
        "values": [
            [1, 0.3],
            [0, 0.5],
            [0, 0.2],
            [1, 0.95],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
        ],
    }
    stat = summarize([row, dict(row, at=15)])["Ironclad"]
    assert stat["winning_openings"] == 1 and stat["winning_roots"] == 2
    assert stat["won"] == 4 and stat["high_by_recorded_score"] == 2
    assert stat["wins_on_selected_action"] == 2 and stat["factual_wins"] == 0
    with pytest.raises(ValueError):
        summarize([dict(row, options=4)])


def test_paired_wins_remain_gated_by_old_score(monkeypatch):
    import g103_score as cli

    monkeypatch.setattr(
        cli, "evaluate", lambda g, full: {"won": int(g["won"]), "joy": 0.5}
    )
    monkeypatch.setattr(cli, "battles", lambda g: [axes(0), axes(0), axes(1), axes(1)])
    g = {
        "won": True,
        "bosses": {
            str(i): {"room": "monster", "act": 1, "cleared": True} for i in range(4)
        },
    }
    output = cli.breakdown(g)
    assert output["scores"]["full"] > 0.7
    assert not output["official_proxy_win"]
    assert output["battles"][-1]["pair_with_previous"] == pytest.approx(1)
    assert output["battles"][0]["pair_with_previous"] is None
    assert output["extension_returns"]["old"] == pytest.approx(0.75)


def test_global_change_in_skip_odds_is_detectable():
    pytest.importorskip("torch")
    from g103_stop import intercept

    before = np.array([0.2, 0.5])
    after = np.array([1 / 9, 1 / 3])
    result = intercept(before, after)
    assert result["constant_fraction"] == pytest.approx(1)
    assert result["lower"] == 2
    assert result["delta_log_odds"][0] == pytest.approx(-np.log(2))
    assert intercept(before, before)["constant_fraction"] is None
    with pytest.raises(ValueError):
        intercept(before, np.array([0.0, 0.4]))


def test_gate_and_card_order_effects_sum_to_total_change():
    pytest.importorskip("torch")
    from g103_stop import decomposition

    row = {"cls_kind": np.array([17, 18, 17])}
    y = np.zeros((3, 3, 9))
    y[:, :, 2] = [0.1, 0.5, 0.9]
    p = np.array([0.6, 0.2, 0.2])
    q = np.array([0.3, 0.4, 0.3])
    gap, gate, rank = decomposition(row, y, p, q)
    assert gap[3] == pytest.approx(0.2)
    assert gate[3] == pytest.approx(0.04)
    assert rank[3] == pytest.approx(0.12)
    assert gate[3] + rank[3] == pytest.approx((q - p) @ y[0, :, 2])


def test_swap_interaction_recovers_combined_change():
    pytest.importorskip("torch")
    from g103_swap import effects

    r = effects(0.2, 0.3, 0.1, 0.4)
    assert r["interaction"] == pytest.approx(0.2)
    assert r["both"] == pytest.approx(
        r["shared_only"] + r["build_only"] + r["interaction"]
    )


def test_optimizer_path_is_continuous_and_telescopes():
    pytest.importorskip("torch")
    from g103_credit import split

    before = np.array([[0.2, 0.3], [0.25, 0.2]])
    mid = np.array([[0.21, 0.25], [0.21, 0.15]])
    after = np.array([[0.25, 0.2], [0.24, 0.16]])
    result = split(before, mid, after)
    assert np.allclose(result["total"], [0.04, -0.14])
    assert np.allclose(result["main"], [-0.03, -0.1])
    assert np.allclose(result["transfer"], [0.07, -0.04])
    with pytest.raises(ValueError):
        split(before, mid, after + 0.01)
