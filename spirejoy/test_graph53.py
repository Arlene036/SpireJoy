"""Guard fit/test boundaries, group intervention and held-out decisions."""

import numpy as np
import pytest

from g52_play import TEST as OLD
from g53_data import SPLIT
from g53_play import ARMS, settings
from g53_screen import DEV, TEST, TYPES


def test_openings_and_choice_scopes():
    ids = [*TEST, *DEV, *OLD, *range(146700000, 146700512)]
    for s, n in SPLIT.values():
        ids.extend(range(s, s + n))
    assert len(ids) == len(set(ids))
    assert len(TEST) == 1000
    assert len(TYPES["all"]) == len(set(TYPES["all"]))
    assert 10 not in TYPES["all"]
    assert TYPES["map"] == (9,)


def test_matched_inference(monkeypatch):
    monkeypatch.setenv("SPIRE_FORK53", "8")
    cmd, base = settings("edge", "Silent", 1)
    assert "SPIRE_FORK53" not in base
    for key in ("off", "gain"):
        other, env = settings(key, "Silent", 1)
        assert cmd == other
        assert {k for k in env.keys() | base.keys() if env.get(k) != base.get(k)} == {
            "SPIRE_RELATION"
        }
    for k, cfg in ARMS.items():
        cmd, env = settings(k, "Ironclad", 123)
        assert ("SPIRE_NAV53" in env) == (cfg.route != "base")
        if cfg.route != "base":
            assert env["SPIRE_KIND53"] == "9"
        assert ("SPIRE_BLIND51" in env) == cfg.planner
        assert ("SPIRE_GATE52" in env) == (k not in ("win", "pre", "strict"))
        if k in ("win", "pre", "strict"):
            assert cmd[1] == cmd[-1] and cmd[1].parent == cmd[2].parent


def test_map_targets_and_unseen_stream():
    pytest.importorskip("torch")
    from g53_audit import transfer
    from g53_nav import qvalues

    v = np.zeros((2, 3, 5))
    v[0, 1, 0] = 1
    v[:, :, 1] = 0.4
    v[:, :, 2] = 7
    v[:, 2, 3:] = [1, 10]
    assert np.allclose(qvalues(v, "terminal"), [0.2, 0.45, 0.2])
    assert np.allclose(qvalues(v, "progress"), [0.2, 0.45, 0.6])
    with pytest.raises(ValueError):
        qvalues(v, "unknown")
    assert np.allclose(transfer(np.ones((3, 4))), [0, 0])
    assert np.allclose(transfer(np.eye(2)), [0.5, -0.5])
    assert np.allclose(transfer(np.tile([0, 1], (3, 1))), [0.5, 0.5])


def test_rotate_does_not_move_skip_or_pad():
    torch = pytest.importorskip("torch")
    from g53_audit import rotate

    e = torch.arange(5.0).reshape(1, 5, 1)
    out = rotate(e, torch.tensor([[17, 18, 17, 17, 0]]))
    assert out.flatten().tolist() == [3.0, 1.0, 0.0, 2.0, 4.0]
    assert e.flatten().tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
