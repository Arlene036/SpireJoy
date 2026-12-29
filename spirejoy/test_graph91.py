"""Check study boundaries, per-menu loss direction and observation gaps."""

from collections import Counter
from pathlib import Path

import pytest


def test_matched_arms():
    from g90_play import TEST as BEFORE
    from g91_play import ARMS, PAIRS, TEST

    assert len(TEST) == len(set(TEST)) == 1000
    assert set(TEST).isdisjoint(BEFORE)
    assert set(ARMS) == {k for pair in PAIRS for k in pair}
    for k in ("binary", "base", "prior", "shared"):
        assert ARMS[k]._replace(arm="full") == ARMS["full"]
    for k in ("prior", "full"):
        assert ARMS[k]._replace(horizon="retain") == ARMS[k + "_retain"]
        assert ARMS[k]._replace(horizon="none") == ARMS[k + "_net"]
    assert ARMS["off"]._replace(graph=4) == ARMS["boost"]


def test_search_settings():
    from g91_mix import BIN, configure

    for key, mode, worlds in (("long", 35, 3), ("none", 35, 0), ("retain", 38, 3)):
        cmd = [Path("other")]
        env = {"SPIRE_BLIND51": "3,4,30,110,130,150,33,4", "SPIRE_EXTRA54": "65"}
        configure(cmd, env, key)
        assert cmd == [BIN]
        assert env["SPIRE_BLIND51"] == f"{worlds},4,30,110,130,150,{mode},4"
        with pytest.raises(ValueError):
            configure(cmd, env, "long")


def test_local_loss_weights():
    torch = pytest.importorskip("torch")
    from g91_policy import weights

    counts = Counter()
    assert weights([[(None, None), (1, 1)]], counts) is None
    assert weights([[(0, None), (0, None)]], counts) is None
    assert weights([[(1, 0.5), (1, 0.5)]], counts) is None
    assert counts["unknown"] == 1
    q = weights([[(0, None), (1, 0.25), (1, 0.75)]], counts)
    assert q.sum().item() == pytest.approx(1)
    assert q[1, 0] == q[2, 0] > q[2, 1] > 0
    assert not torch.triu(q).any()
    with pytest.raises(ValueError):
        weights([[(1, None), (0, None)]], counts)
    with pytest.raises(ValueError):
        weights([[(1, 1.01), (1, 0.1)]], counts)


def test_comparison_excludes_first_draft_replica_and_keeps_rollout_values():
    pytest.importorskip("torch")
    from g91_policy import local_examples

    def arm(w):
        return {
            "streams": [
                {"next_clear": (int(t), 0.5 if int(t) else None), "joy": 0.2, "won": 0}
                for t in w
            ]
        }

    r = {
        "branches": [arm("1000"), arm("0111")],
        "n_classes": 2,
        "is_combat": False,
        "dtype": 10,
        "edge": "ignored",
    }
    groups, counts = local_examples([({}, [r])])
    [(x, w)] = groups["draft"]
    assert "branches" not in x and "edge" not in x
    assert w[1, 0] == 1 and w[0, 1] == 0
    assert counts["draft"]["survival"] == 3
    assert all(
        s["joy"] == 0.2 and s["won"] == 0 and s["next_clear"] in (0, 1)
        for b in r["branches"]
        for s in b["streams"]
    )
    r["branches"] = [arm("00"), arm("01")]
    with pytest.raises(ValueError):
        local_examples([({}, [r])])


def test_encoder_is_open_and_build_output_is_private():
    pytest.importorskip("torch")
    from g86_warm import fresh
    from g89_policy import PRIVATE
    from g91_policy import Transfer

    net, _ = fresh()
    tutor = Transfer(net)
    params = {id(p) for p in tutor.params}
    for k, p in net.named_parameters():
        expected = (
            k.startswith("base.")
            and not k.startswith("base.head_ooc.")
            and p.requires_grad
        )
        assert (id(p) in params) == expected, k
    import g89_policy

    assert g89_policy.PRIVATE == PRIVATE


def test_no_target_card_inputs():
    for module in ("policy", "train", "mix", "play"):
        source = Path(f"g91_{module}.py").read_text().lower()
        for text in (
            "master_planner",
            "corrosive_wave",
            "thrash",
            "juggling",
            "community",
            "graph15",
            "human_label",
            "champions",
            "deck_size",
            "hp_reward",
        ):
            assert text not in source


def test_opposite_boss_results_do_not_count_draws_as_failures():
    pytest.importorskip("torch")
    from g91_stress import battle_exceptions

    win = {
        "opening": 11,
        "menu": "a",
        "clear": 1,
        "burst": 0.9,
        "chain": 0.1,
        "flow": 0.2,
        "reuse": 0,
        "proxy": 0.4,
    }
    loss = dict(win, clear=0, burst=0.2, chain=0.8, proxy=0.45)
    both = battle_exceptions([win, loss, loss], [loss, win, loss])
    assert both["flips"] == 2
    assert both["a_only"] == both["b_only"] == 1
    assert both["axes"]["proxy"]["no_better"] == 2
    assert both["axes"]["burst"]["no_better"] == 0
    assert (
        battle_exceptions([win], [win])["axes"]["burst"]["winner_minus_loser"] is None
    )
    with pytest.raises(ValueError):
        battle_exceptions([win], [dict(loss, menu="other")])


def test_raw_combat_preferences_report_competing_actions_only():
    pytest.importorskip("torch")
    import numpy as np

    from g91_stress import by_kind

    row = {"cls_kind": [1, 2, 3, 4]}
    p = np.array([0.5, 0.2, 0.2, 0.1])
    q = np.array([0.2, 0.6, 0.1, 0.1])
    a = by_kind(row, p, q)
    assert a["stop_with_card"] == pytest.approx(0.2)
    assert a["potion_with_card"] == pytest.approx(0.1)
    assert a["top_changed"] == a["play_changed"] == 1
    b = by_kind({"cls_kind": [3, 4]}, p[2:], q[2:])
    assert "potion_with_card" not in b and "stop_with_card" not in b


def test_draft_shift_conditions_on_taking_and_rejects_gate_change():
    pytest.importorskip("torch")
    import numpy as np

    from g91_gap import contrast

    m = {
        "take": [True, True, False],
        "returns": [[[1, 1], [0, 0], [1, 0]], [[0, 0.4], [0, 0], [1, 1]]],
    }
    row = {"edge": np.zeros((3, 10))}
    a, b = np.array([0.2, 0.4, 0.4]), np.array([0.4, 0.2, 0.4])
    assert contrast(m, row, a, a) is None
    with pytest.raises(ValueError):
        contrast(m, row, a, b)
    row["edge"][0, 0] = 1
    x = contrast(m, row, a, b)
    assert x["both_help"] and not x["both_hurt"] and x["top"]
    assert x["shift"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        contrast(m, row, a, np.array([0.2, 0.3, 0.5]))
