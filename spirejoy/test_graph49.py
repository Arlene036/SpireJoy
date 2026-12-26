"""Game-free checks for natural screening, paired intervention and two phases."""

import numpy as np
import pytest

from g49_bank import BANK, TEST
from g49_data import FIRST, cohort, labels
from g49_dose import EXTRA, install
from g49_play import BASE, config, extra


def test_screen_predeclared_and_late_only():
    train, panel = (set(range(i, i + n)) for i, n in BANK.values())
    assert len(set(TEST)) == 1000
    assert not train & panel and not (train | panel) & set(TEST)
    s = min(train)
    r = [s, "Silent", 2, 0, [], 0]
    assert cohort("train", r)[2] == 1
    r[0] += FIRST["train"]
    assert cohort("train", r) is None
    r[4] = [[3, 2, "ordinary", 0]]
    assert cohort("train", r)[2] == 0
    r[5] = 1
    assert cohort("train", r) is None


def test_fork_requires_factual_repeat_and_all_options():
    base = {
        "kg": [[9, None, None, None, [0, 0]]],
        "bosses": {},
        "won": 0,
        "floor": 1,
        "deck": [],
    }
    forks = [dict(base, fork=[9, 1, 0, 1, 2, None])] + [
        dict(base, fork=[9, 1, t, i, 2, None]) for t in (1, 2) for i in range(2)
    ]
    rows = [{"index": 9, "n_classes": 2, "dtype": 10, "a": 1}]
    with pytest.raises(ValueError, match="incomplete"):
        labels(base, forks[:-1], rows)
    with pytest.raises(ValueError, match="unmatched"):
        labels(base, [*forks[:-1], forks[-2]], rows)
    with pytest.raises(ValueError, match="factual"):
        labels(dict(base, deck=[1]), forks.copy(), rows)
    with pytest.raises(ValueError, match="censored"):
        labels(base, [*forks[:-1], dict(forks[-1], cap=True)], rows)


def test_link_dose_preserves_combat_and_frozen_policy(monkeypatch):
    from g49_play import ARMS

    for k in EXTRA:
        monkeypatch.setitem(ARMS, k, None)
    install()
    a = config("joint49")
    assert not extra(config("ref49"), BASE)
    for key, scale in {"blind49": 0, "loud49": 4, **EXTRA}.items():
        b = config(key)
        assert b == dict(a, scale=scale)
        assert extra(b, BASE) == dict(extra(a, BASE), SPIRE_LINK49=str(float(scale)))


def test_targets_keep_wins_out_of_pretraining():
    pytest.importorskip("torch")
    from g49_train import target

    v = np.zeros((2, 3, 7))
    row = {"dtype": 1, "n_classes": 3, "returns": v}
    v[:, 1, 0] = 1
    assert not target(row, "joy").any()
    assert target(row, "strict")[1] > 0
    v[:] = 0
    v[:, 0, 4] = 1
    assert not target(row, "strict").any()
    assert target(row, "assisted")[0] > 0
    v[0, 0, 1] = 1
    v[1, 1, 1] = 1
    assert not target(row, "joy").any()
    v[1, :, 1] = v[0, :, 1]
    y = target(row, "joy")
    assert y[0] > y[1] and abs(y.sum()) < 1e-8
    v[:, :, 1] += np.array([[0.11], [0.19]])
    np.testing.assert_allclose(y, target(row, "joy"))


def test_masked_centering_and_coverage():
    t = pytest.importorskip("torch")
    from g49_train import cycle, losses

    z = t.tensor([[1.0, 2.0, -10.0], [7.0, 6.0, 5.0]])
    y = t.tensor([[0.0, 2.0, 0.0], [3.0, 2.0, 1.0]])
    m = t.tensor([[True, True, False], [True, True, True]])
    assert losses(z, m, y).item() == pytest.approx(0.125)
    assert losses(z, m, y) == losses(z + t.tensor([[4.0], [-1.0]]), m, y)
    schedule = cycle([0, 1, 2], 8, np.random.default_rng(411))
    assert sorted(map(schedule.count, [0, 1, 2])) == [2, 3, 3]


def test_pretraining_isolation():
    from g49_play import ARMS, source
    from g49_pre import pretraining

    previous = source("joint49")
    with pytest.raises(RuntimeError), pretraining() as key:
        assert source(key) == "joy48"
        raise RuntimeError("interrupt")
    assert "pre49" not in ARMS and source("joint49") == previous


def test_do_not_count_redrawn_as_kept(monkeypatch):
    import g49_ablate as ab

    monkeypatch.setattr(ab, "raw", lambda *_: {"ledger": [(3, 2, 1)]})
    b = {
        "zones": [[0, 1, [[7, 8]]], [2, 2, [[7, 8]]]],
        "events": [
            [0, [1, 0, 0, ["discard", 7]]],
            [1, [2, 0, 0, ["draw", 7]]],
            [2, [2, 0, 0, ["play", 8]]],
        ],
    }
    c = ab.hand(b)
    assert c["retained_candidates"] == c["next_play"] == c["next_credited"] == 1


def test_retest_does_not_share_openings():
    from g49_followup import EXTRA
    from g49_report import PRIOR, REPEAT48

    assert len(set(EXTRA)) == 1000
    assert set(EXTRA).isdisjoint([*TEST, *PRIOR, *REPEAT48])
    for start, n in BANK.values():
        assert set(EXTRA).isdisjoint(range(start, start + n))


def test_menu_counterfactual_keeps_same_name_and_skip(monkeypatch):
    pytest.importorskip("torch")
    import g49_menu as m

    row = {
        "a": 1,
        "edge": np.zeros((3, 10)),
        "dtype": 10,
        "logits": np.zeros(3),
        "candidates": [[17, 12], [17, 12], [18, 0]],
    }
    monkeypatch.setattr(m, "reference", lambda rows: [np.zeros(3)])
    monkeypatch.setattr(m, "changes", lambda *args: [np.zeros(3)])
    res = m.compare([row], {12: ("card", "EXAMPLE")})
    c = res["cards"]["EXAMPLE"]
    assert c["chosen"] == c["n"] == 1 and c["off"] == pytest.approx(2 / 3)
    row["logits"][0] = 3
    with pytest.raises(ValueError, match="score mismatch"):
        m.compare([row], {12: ("card", "EXAMPLE")})
