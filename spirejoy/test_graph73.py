"""Two-stream coverage, counterfactual pairing and self-play objectives."""

from copy import deepcopy

import numpy as np
import pytest

from g73_collect import aggregate, local
from g73_play import ARMS, KEYS, TEST, folder
from g73_windows import measure, single_stream
from joyrm.scratch27 import reward


def test_actor_mapping_and_disjoint_block():
    assert len(set(TEST)) == 1000 and min(TEST) > 186900005
    assert len({folder(ARMS[k]) for k in KEYS}) == len(KEYS)
    for k in ("boost", "off", "block"):
        assert folder(ARMS[k]) == folder(ARMS["full"])
    assert ARMS["boost"].graph == 4 and ARMS["off"].graph == 0


def test_only_recent_clears_in_window():
    g = {"won": 0, "bosses": {str(i): {"cleared": i < 4} for i in range(5)}}
    assert local(g, 1) == 1
    assert local(g, 2) == pytest.approx(2 / 3)
    assert local(g, 4) == 0
    assert local(g, 5) == 0
    assert local({"won": 1, "bosses": {}}, 0) == 1
    with pytest.raises(ValueError):
        local(g, 6)


def test_counterfactual_flips_and_zeros():
    row = {
        "chosen": 1,
        "options": 3,
        "values": [[0, x, 0, 0, 1, 0] for x in [1, 0.5, 0, 0.5, 1, 0]],
    }
    stats, gain = measure(row, "full")
    assert stats["agree"] == 2 and stats["reverse"] == 1
    assert stats["rollouts"] == 6 and stats["options"] == 3
    assert gain["fit"] > gain["replicate"]
    assert measure(row, "win")[0]["ties"] == 3
    assert single_stream(row)["values"] == [x[:5] for x in row["values"][:3]]
    with pytest.raises(ValueError):
        measure({**row, "values": row["values"][:-1]}, "mean")


@pytest.mark.parametrize("variant", KEYS)
def test_joint_fork_average_and_progress(variant):
    pytest.importorskip("torch")
    from g73_policy import returns, value

    options = [
        {"won": 0, "joy": 0.6, "local": 1, "acts": 1, "cleared": 3},
        {"won": 1, "joy": 0.2, "local": 1, "acts": 2, "cleared": 6},
    ]
    before = deepcopy(options)
    pooled = aggregate(options)
    main = {"won": 0, "joy": 0.3, "acts": 1, "cleared": 2}
    fitted = returns([(main, [{"branches": [pooled]}])], variant)
    phase = "win" if variant == "win" else "joint"
    assert fitted[0][0] == main and options == before
    x = fitted[0][1][0]["branches"][0]
    assert reward(x, phase) == pytest.approx(
        np.mean([value(k, variant) for k in options])
    )
    assert value(pooled, variant) == pytest.approx(
        0.575 if variant == "future" else 0.5 if variant == "win" else 0.45
    )
    assert pooled["won"] == 0.5


def test_consensus_invariant_to_stream_order_and_action_permutation():
    torch = pytest.importorskip("torch")
    from g73_policy import pair_weights

    y = torch.tensor([[0.9, 0.5, 0.1], [0.8, 0.2, 0.3]], dtype=torch.double)
    w, m = pair_weights(y, "full")
    assert m[1, 2] == 0 and m[0, 1] == pytest.approx(0.4)
    assert float(w.sum()) == pytest.approx(0)
    assert torch.equal(w, pair_weights(y.flip(0), "full")[0])
    assert torch.allclose(w.flip(0), pair_weights(y.flip(1), "full")[0])
    assert pair_weights(y, "mean")[0].count_nonzero() == 0
    assert torch.allclose(pair_weights(y, "all")[0], (y.mean(0) - y.mean()) / 3)
    with pytest.raises(ValueError):
        pair_weights(y[:1], "full")


def test_duplicate_ties_do_not_reward_actions():
    torch = pytest.importorskip("torch")
    from g73_policy import pair_weights

    y = torch.tensor([[0.9, 0.9], [0.8, 0.2]])
    assert pair_weights(y, "full")[0].count_nonzero() == 0
    assert pair_weights(y, "all")[0].count_nonzero() == 2


def test_one_step_policy_gain_excludes_single_lucky_stream():
    pytest.importorskip("torch")
    from g73_probe import diff

    y = np.array([[0.5, 0.6, 0.8, 0.3], [0.5, 0.7, 0.2, 0.4]])
    p = np.array([0.94, 0.02, 0.02, 0.02])
    q = np.array([0.997, 0.001, 0.001, 0.001])
    result = diff(p, q, y)
    assert result["better"] == pytest.approx(0.019)
    assert result["worse"] == pytest.approx(0.019)
    with pytest.raises(ValueError):
        diff(p, q, y[:1])


def test_draft_swap_uses_paired_openings():
    from g73_cross import FIELDS, estimate

    def row(x):
        return [{"hero": "Ironclad", "opening": 100, **dict.fromkeys(FIELDS, x)}]

    effects = estimate(row(0), row(1), row(0), row(0))
    assert effects["draft"]["act1"] == [0.5] * 3
    assert effects["rest"]["act1"] == [-0.5] * 3
    assert effects["interaction"]["act1"] == [-1] * 3
    wrong = row(1)
    wrong[0]["opening"] += 1
    with pytest.raises(ValueError, match="unpaired"):
        estimate(row(0), wrong, row(0), row(0))


def test_rare_groups_and_skip_value():
    pytest.importorskip("torch")
    from g73_rare import skip_gap, skip_report, split

    take = [True, False, True]
    q = np.array([0.99, 0.007, 0.003])
    p = np.array([0.988, 0.005, 0.007])
    y = np.array([[0.4, 0.6, 0.1], [0.6, 0.7, 0.3]])
    x = split(take, y, p, q)
    assert x["better_skip"] == pytest.approx([0.007, 0.005, 1])
    assert x["worse_cards"] == pytest.approx([0.003, 0.007, 1])
    gaps = skip_gap(take, y, p)
    assert gaps["vs_best"] == pytest.approx([0.2, 0.1])
    assert skip_report([gaps])["vs_policy"]["pos"] == 1
    assert skip_report([gaps])["vs_policy"]["skip_neg"] is None
