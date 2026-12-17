from collections import Counter
from copy import deepcopy

import numpy as np
import pytest


def test_verifies_action_streams_and_fixed_prefix():
    from v91_collect import streams
    from v918_collect import SALT, check_streams

    seed = 843
    gen = streams(seed ^ 0x9ABA60F ^ SALT)
    old = [{"end": 1}]
    new = deepcopy(old)
    for r in range(4):
        stream = next(gen)
        for a in range(2):
            fork = [0, 1, r, a, 2]
            old.append({"fork": fork})
            new.append(
                {
                    "fork": fork,
                    "action_stream": stream,
                    "counts": [0, 1],
                    "suffix_law": "tail4",
                    "start": len(new),
                    "end": len(new) + 1,
                    "explore": [4, [0, 0]],
                    "picks": [],
                }
            )
    first, second = check_streams("Silent", seed, old, new)
    assert len(second) == 4 and not first.intersection(second)
    new[-1]["action_stream"] += 1
    with pytest.raises(ValueError, match="action stream"):
        check_streams("Silent", seed, old, new)
    new[0]["end"] = 0
    with pytest.raises(ValueError, match="natural"):
        check_streams("Silent", seed, old, new)


def test_confirmed_labels_must_survive_a_new_mean_without_reversing():
    from v918_confirm import flags

    g = np.ones((4, 2, 2))
    g[:, 1, 1] = 0.2
    tie = np.ones_like(g)
    stats = Counter()
    assert flags(g, g, stats) == [True]
    assert flags(g, tie, stats) == [False]
    assert flags(g, g[:, ::-1], stats) == [False]
    assert flags(tie, g, stats) == []
    assert (
        stats["pairs"] == 3
        and stats["confirmed"] == stats["reversed"] == stats["tied"] == 1
    )
    assert stats["strictly_reselected"] == 1
    assert stats["all_win_twice"] == 3
    with pytest.raises(ValueError, match="unmatched"):
        flags(g, g[:3], stats)


def test_confirmed_labels_permute_with_actions():
    from v92_rank import stable_pairs
    from v918_confirm import flags

    old = np.ones((4, 3, 2))
    old[:, :, 1] = [1.0, 0.5, 0.0]
    fresh = old[:, [1, 0, 2]]

    def kept(perm):
        before = old[:, perm]
        mask = flags(before, fresh[:, perm], Counter())
        return {
            (perm[i], perm[j])
            for (i, j), ok in zip(stable_pairs(before, 0.8), mask, strict=True)
            if ok
        }

    assert kept([0, 1, 2]) == kept([2, 0, 1]) == {(0, 2), (1, 2)}


def test_confirmation_loss_only_vetoes_labels(monkeypatch):
    torch = pytest.importorskip("torch")
    import v9_train

    model = torch.nn.Linear(1, 3, bias=False, dtype=torch.double)

    def forward(model, chunk, *args, **kwargs):
        scores = model(torch.ones((len(chunk), 1), dtype=torch.double))
        return scores, None, scores.detach()

    monkeypatch.setattr(v9_train, "checked_forward", forward)
    menus = [(role, {"n_tok": 4}, np.ones((4, 3, 2))) for role in v9_train.ROLES]

    def run(masks=None):
        return v9_train.ranking(
            model,
            menus,
            0.8,
            select_pairs=lambda *_: [(1, 0), (2, 1)],
            fix_spread=True,
            pair_masks=masks,
        )

    grad, base = run()
    g1, one = run([[True, False]] * 2)
    g2, two = run([[False, True]] * 2)
    assert one["confirmed_pairs"] == 2 and one["pairs"] == base["pairs"] == 4
    assert one["loss"] + two["loss"] == pytest.approx(base["loss"])
    torch.testing.assert_close(grad["weight"], g1["weight"] + g2["weight"])
    none, zero = run([[False, False]] * 2)
    assert zero["loss"] == 0 and not torch.count_nonzero(none["weight"])
    for malformed in ([], [[True], [True]], [[True, True], [1, 0]]):
        with pytest.raises(ValueError, match="confirmation"):
            run(malformed)


def test_confirmation_requires_all_legal_menus(tmp_path):
    from v9_collect import collect

    with pytest.raises(ValueError, match="locked menu"):
        collect(tmp_path, [], [1], "tail4_confirm")


def test_resampling_preserves_group_dependence_and_pair_weights():
    from v918_repeatability import summarize

    x = [[1, 0.4, -0.2, 0], [3, 0.6, 0.3, 3]]
    r = summarize(x)
    assert r["pairs"] == 4 and r["seed_groups"] == 2
    assert r["original_delta_R"] == 0.25
    assert r["repeat_delta_R"] == pytest.approx(0.025)
    assert r["repeat_positive_fraction"] == 0.75
    assert r["repeat_positive_fraction_95"] == [0, 1]
    assert r["repeat_delta_R_95"] == pytest.approx([-0.2, 0.1])
    with pytest.raises(ValueError, match="nonempty"):
        summarize([[0, 0, 0, 0]] * 2)


def test_observed_additions_and_manual_plays_are_distinct():
    import json

    from v918_decks import observe

    def step(n, deck, action, played=None):
        return json.dumps({"ix": n, "deck": deck, "action": action, "played": played})

    rows = [
        step(0, ["A", "A"], "transform_deck_card"),
        step(1, ["A", "B"], "shop_buy_card"),
        step(2, ["A", "B", "B"], "play", "C_CARD"),
        step(3, ["A", "B", "B"], "play", "C_CARD"),
        step(4, ["A", "B", "B"], "pick_card_reward"),
    ]
    game = {
        "start": 0,
        "end": 5,
        "deck": [["B", True], ["B", False], ["A", True], ["D", False]],
    }
    result = observe(game, rows)
    assert "A" not in result
    assert result["B"]["additions"] == 2 and result["B"]["additions_runs"] == 1
    assert (
        result["B"]["after_transform_deck_card"]
        == result["B"]["after_shop_buy_card"]
        == 1
    )
    assert result["D"]["after_pick_card_reward"] == 1
    assert (
        result["C"]["manual_plays"] == 2
        and result["C"]["manual_plays_runs"] == 1
        and not result["C"]["additions"]
    )
    with pytest.raises(ValueError, match="missing observation"):
        observe(game, rows[::-1])
    with pytest.raises(ValueError, match="unbranched"):
        observe(dict(game, fork=[]), rows)
