from copy import deepcopy

import pytest


def test_new_panels_are_disjoint_and_ordered(monkeypatch):
    pytest.importorskip("torch")
    import v921_collect as collect
    from v98_run import batch_for_epoch, train

    collect.split()
    assert "".join(batch_for_epoch(i, True, fresh=True) for i in range(1, 5)) == "ABCD"
    assert "".join(batch_for_epoch(i, True) for i in range(1, 5)) == "ABAB"
    with pytest.raises(ValueError, match="fresh"):
        batch_for_epoch(2, False, fresh=True)
    with pytest.raises(ValueError, match="fresh"):
        train(fresh_batches={}, private_rank=True)
    monkeypatch.setitem(collect.FRESH, "D", collect.FRESH["C"])
    with pytest.raises(ValueError, match="overlapping"):
        collect.split()


def test_budget_preserves_weight_and_forced_coverage():
    pytest.importorskip("torch")
    from v921_run import verify_budget

    base = dict.fromkeys(
        (
            "alpha",
            "rank_alpha",
            "source",
            "calibration",
            "build_lam",
            "fix_spread",
            "epoch",
            "pair_selector",
            "suffix_temperature",
            "all_suffix_rewards",
            "build_head_lr_multiplier",
            "boss_pool",
            "tail",
            "fixed_bias",
            "training_A",
            "pairs_A",
        ),
        1,
    )
    trial = {
        **base,
        "batch": "C",
        "training": {
            "Ironclad_starts": 8,
            "Silent_starts": 8,
            "suffixes": 16,
            "options": 4,
            "menus": 1,
        },
        "ppo": {"weight": 4096, "heated_draws": 14},
        "ranking": {"menus": 1},
        "gradient": {"coef": 0.12},
    }
    stats = {
        "Ironclad": {"suffixes": 16, "decisions": 14},
        "Silent": {"suffixes": 0, "decisions": 0},
    }
    verify_budget(base, trial, "C", stats)
    for part, key in (
        ("ppo", "weight"),
        ("ppo", "heated_draws"),
        ("training", "options"),
        ("ranking", "menus"),
        ("training", "Ironclad_starts"),
    ):
        changed = deepcopy(trial)
        changed[part][key] += 1
        with pytest.raises(ValueError, match="budget"):
            verify_budget(base, changed, "C", stats)
    with pytest.raises(ValueError, match="treatment"):
        verify_budget(base, dict(trial, diagnostic_rank=True), "C", stats)
    with pytest.raises(ValueError, match="setting"):
        verify_budget(base, dict(trial, alpha=0.2), "C", stats)


def test_census_rejects_incomplete_and_duplicate_parents():
    pytest.importorskip("torch")
    from v921_collect import coverage

    records = {("Silent", 1): {}, ("Ironclad", 1): {}}
    for tasks in [[("Silent", 1, None)], [("Silent", 1, None)] * 2]:
        with pytest.raises(ValueError, match="incomplete"):
            coverage(tasks, records, {})


def test_cross_keeps_reference_and_distinguishes_deck_from_reward():
    pytest.importorskip("torch")
    from v921_cross import NAME, summarize

    a = [((1, 0.5), [1], ["a"]), ((1, 0.5), [2], ["b"])]
    b = [((1, 0.75), [1], ["c"]), ((1, 0.5), [3], ["b"])]
    ref = {
        "V9.14": {"wins": 2, "mean_per_start": 0.5},
        NAME: {"wins": 2, "mean_per_start": 0.625},
    }
    result = summarize([a, b, a, b], 1, ref)
    assert result["paired"]["build_given_C14"]["WM"]["delta"] == 0.125
    assert result["paired"]["combat_given_B21"]["WM"]["delta"] == 0
    d = result["details"]["joint"]
    assert d["same_reward_history"] == d["same_final_deck"] == 1
    assert d["same_rewards_and_end_deck"] == 0
    with pytest.raises(ValueError, match="joint evaluation"):
        summarize([a, b, a, a], 1, ref)


def test_common_wins_do_not_mix_with_wins_gained_or_lost():
    pytest.importorskip("torch")
    from v921_pairs import decompose

    win = ((1, 0.5), [], [])
    loss = ((0, 0), [], [])
    good = ((1, 1), [], [])
    a = [win, loss, win, loss]
    b = [good, win, loss, loss]
    d = decompose(a, b, 2)["outcomes"]
    assert d["common_wins"]["count"] == 1
    assert d["common_wins"]["contribution_per_start"] == 0.125
    assert d["gained"]["contribution_per_start"] == 0.125
    assert d["lost"]["contribution_per_start"] == -0.125
    assert d["neither"]["contribution_per_start"] == 0
    with pytest.raises(ValueError, match="win-weighted"):
        decompose(a, b[:-1] + [((0, 0.5), [], [])], 2)


def test_window_covers_turn_eight_and_counts_only_manual_plays_in_wins():
    pytest.importorskip("torch")
    from v921_pairs import timing

    events = [
        (i, (t, 0, 0, ["play", i, "card", auto]))
        for i, (t, auto) in enumerate([(8, False), (9, False), (10, True)])
    ]
    game = {"won": True, "bosses": {"a": {"events": events}, "b": {"events": events}}}
    result = timing(game)
    assert result["manual_plays"] == 4
    assert result["late_manual_plays"] == result["fights_with_late_play"] == 2
    assert result["wins_with_late_play"] == 1
    assert not timing({**game, "won": False})
