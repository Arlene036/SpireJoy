"""Budget, origin, logit controls and one-decision replay invariants."""

import numpy as np
import pytest

from g55_bank import FIELDS
from g65_policy import FRESH, STEPS
from g67_play import TEST as PRIOR
from g68_panel import COUNT, START, compare
from g68_pilot import DEV, PLANS
from g68_play import ARMS, TEST, folder, settings


def test_split_and_budget():
    assert len(set(TEST)) == len(TEST) == 1000
    assert set(TEST).isdisjoint(
        [*PRIOR, *DEV, *range(START, START + COUNT), *range(FRESH, FRESH + 8 * STEPS)]
    )
    for short, long in [("one", "short"), ("wide", "robust"), ("wide", "long")]:
        assert PLANS[short][0] == PLANS[long][0] + 2
        assert PLANS[short][2] == 0 < PLANS[long][2]


@pytest.mark.parametrize(("base", "alternative"), [("full", "flat"), ("deep", "wide")])
def test_only_search_changes(base, alternative):
    assert folder(ARMS[base]) == folder(ARMS[alternative])
    a, x = settings(base, "Silent", TEST[0])
    b, y = settings(alternative, "Silent", TEST[0])
    assert a == b
    assert {k for k in set(x) | set(y) if x.get(k) != y.get(k)} == {
        "SPIRE_BLIND51",
        "SPIRE_EXTRA54",
    }
    assert x["SPIRE_BLIND51"] == "3,4,20,110,160,150,29,4"
    assert y["SPIRE_BLIND51"] == "3,6,20,110,160,150,3,4"
    assert x["SPIRE_EXTRA54"] == "65"
    assert x["SPIRE_FAMILIES60"] == y["SPIRE_FAMILIES60"]


def test_menu_differences_use_same_future():
    q = np.zeros((2, len(FIELDS)))
    q[0, FIELDS.index("clear1")] = 1
    a = {"raw": [0, 0], "a": [0, -3], "b": [-3, 0], "q": q}
    out = compare(a)
    pair = out["full-flat"]
    assert pair["flip"] == 1 and pair["tv"] == pytest.approx(pair["clear1"])
    assert pair["clear1"] > 0 and pair["win"] == 0
    assert out["full-only_search"]["tv"] == 0
    rev = compare({k: np.asarray(v)[::-1] for k, v in a.items()})
    assert rev["full-flat"] == pytest.approx(pair)
    assert compare(dict(a, b=a["a"]))["full-flat"]["tv"] == 0


def test_share_exact_origin():
    pytest.importorskip("torch")
    from g68_train import KEYS, parent, search

    assert {k: parent(k) for k in KEYS} == {
        "full": "full",
        "wide": "full",
        "win": "win",
        "bare": "bare",
    }
    for k in KEYS:
        assert ARMS[k].horizon == search(k)
    with pytest.raises(ValueError):
        parent("arbitrary-checkpoint")


def test_rotated_agreement_excludes_held_results():
    from g68_panel import crossfit

    x = np.zeros((3, 2, len(FIELDS)))
    x[:, 0, FIELDS.index("joy")] = [1, 1, 0]
    x[2, 1, FIELDS.index("joy")] = 1
    q = crossfit(x)
    # The two tied fitting folds use uniform mass. The other one chooses
    # the wrong option on the held stream. Selecting on all three leaks.
    assert q["joy"]["informative"] == pytest.approx(1 / 3)
    assert q["joy"]["held"] == pytest.approx(-1 / 6)
    assert q["joint"]["held"] == pytest.approx(-1 / 12)
    assert q["win"]["informative"] == 0
    assert q["joy"]["fitted"] == pytest.approx(1 / 6)
    x[:, 0, FIELDS.index("clear3")] = 1
    assert crossfit(x)["three"]["held"] == pytest.approx(0.5)
    assert crossfit(x[::-1, ::-1])["three"]["held"] == pytest.approx(0.5)


def test_separate_take_probability_from_ranking():
    from g68_graph import decompose

    z = np.zeros(3)
    take = np.array([True, True, False])
    q = np.zeros((2, 3, len(FIELDS)))
    q[:, 0, 1] = 1
    common = decompose(z, np.array([1.0, 1.0, 0.0]), take, q)
    assert common["rank_tv"] == pytest.approx(0)
    assert common["take_shift"] > 0
    changed = decompose(z, np.array([1.0, 0.0, 0.0]), take, q)
    assert changed["take_shift"] == pytest.approx(changed["gate_tv"])
    assert changed["rank_reward"] > 0 and changed["gate_reward"] > 0
    assert changed["total_reward"] == pytest.approx(
        changed["rank_reward"] + changed["gate_reward"]
    )
    for k in changed:
        assert decompose(z, z, take, q)[k] == pytest.approx(0)


def test_paired_tower_gain_and_loss():
    from g68_transfer import difference

    a = [{"act1": x, "complete_j": x / 4} for x in [1, 0, 1, 0]]
    b = [{"act1": x, "complete_j": x / 4} for x in [0, 1, 0, 0]]
    d = difference(a, b)
    assert d["gain"] == 2 and d["loss"] == 1
    assert d["act1"][0] == 0.25
    assert d["joy"][0] == 0.0625
    with pytest.raises(ValueError):
        difference(a[:-1], b)


def test_draft_swap_holds_combat_and_graph_fixed():
    from g68_build import split
    from g68_transfer import configure

    for other in ("base", "full"):
        parent, env = configure(other + "-full", "Ironclad", TEST[0])
        for draft in ("base", "full"):
            c, e = split(other + "-" + draft, "Ironclad", TEST[0])
            assert e == env
            assert c[:-1] == parent[:-1]
            assert c[-1] == settings(draft, "Ironclad", TEST[0])[0][-1]
            assert c[2] == settings("full", "Ironclad", TEST[0])[0][2]


def test_support_menus_require_prior_acquisition_and_current_ownership():
    from g68_support import measure, totals

    offer = [(17, 1), (17, 2), (17, 3), (18, 0)]
    run = {
        "opening": 17,
        "picks": [(1, i, offer, t, i) for i, t in enumerate([0, 1, 3, 2])],
        "context57": [
            (i, deck, [0, 1, 1, 0], [0] * 4, [], [0, 1, 1, 0])
            for i, deck in enumerate([[], ["A_CARD", "A"], ["A"], []])
        ],
    }
    vocab = {i: (0, name) for i, name in enumerate(["", "A", "B_CARD", "C"])}
    rows = measure(run, vocab, {"test": ["B", "C"]}, {"A": "test"})
    assert [r["step"] for r in rows] == [1, 2]
    s = totals(rows)["A"]
    assert s["n"] == s["highest"] == 2 and s["runs"] == s["selected"] == 1
    zero, one, four = s["expected"]
    assert 1 == zero < one < four < 2
    run["context57"][1][-1][0] = 5
    with pytest.raises(ValueError, match="logits"):
        measure(run, vocab, {"test": ["B", "C"]}, {"A": "test"})


def test_temperature_isolated_to_rewards():
    from g68_temp import configure

    a, x = settings("full", "Silent", TEST[1])
    b, y = configure("full-0.35", "Silent", TEST[1])
    assert a == b and {k for k in set(x) | set(y) if x.get(k) != y.get(k)} == {
        "SPIRE_FAMILIES60"
    }
    assert y["SPIRE_FAMILIES60"] == "1,0.35,1"


def test_temperature_split_only_swaps_diagnostic_runner():
    from g68_split import BIN, setup

    cmd, env = settings("full", "Ironclad", TEST[3])
    for mode in ("rank", "gate"):
        new, other = setup(f"full-{mode}", "Ironclad", TEST[3])
        assert new[0] == BIN and new[1:] == cmd[1:]
        assert other == dict(env, SPIRE_SPLIT68=mode)
    with pytest.raises(ValueError, match="unknown split"):
        setup("full-invalid", "Ironclad", TEST[3])
