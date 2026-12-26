"""Cold-start boundaries and factorized-decision regressions."""

import numpy as np
import pytest

from g51_bank import TEST as LAST
from g52_more import command
from g52_panel import jobs
from g52_play import TEST, setup


def test_actor_boundaries():
    assert len(TEST) == len(set(TEST)) == 1000
    assert set(TEST).isdisjoint(
        {s for _, s in jobs()} | set(LAST) | set(range(145100000, 145100512))
    )
    base, _ = setup("pre51", "Silent", 1)
    for key in ("split52", "flat52", "two51", "combat52"):
        cmd, env = setup(key, "Silent", 1)
        assert ("SPIRE_GATE52" in env) == (key == "split52")
        assert "SPIRE_BLIND51" not in env
        if key != "two51":
            assert cmd[1] == base[1]
    cmd, env = command("tuned52", "Silent", 1)
    assert cmd[1] == base[1] and cmd[2].parent == cmd[-1].parent
    assert env["SPIRE_GATE52"] == "1" and "SPIRE_BLIND51" not in env
    off, alt = command("tunedoff52", "Silent", 1)
    assert off == cmd and alt["SPIRE_RELATION"].endswith("off.json")
    assert {k for k in env if alt[k] != env[k]} == {"SPIRE_RELATION"}


def test_indifference_and_permutation():
    pytest.importorskip("torch")
    from g52_neutral import equal_action
    from g52_train import target

    kind = np.array([17, 18, 17, 17])
    q = np.zeros(4)
    assert target(q, kind)[1] == pytest.approx(0.5)
    assert equal_action(q)[1] == pytest.approx(0.25)
    q[2] = 0.05
    order = [2, 1, 3, 0]
    assert target(q, kind).argmax() == 2
    assert target(-q, kind).argmax() == 1
    assert np.allclose(target(q, kind)[order], target(q[order] + 1, kind[order]))
    with pytest.raises(ValueError):
        target(q, [17, 18, 17, 19])


def test_gate_probability_is_invariant_to_card_logit_shift():
    torch = pytest.importorskip("torch")
    from g52_train import logits

    z = torch.tensor([[1.0, 0.25, 0.0, 7.0], [10.0, 0.25, 9.0, 19.0]])
    k = torch.tensor([[17, 18, 17, 0], [17, 18, 17, 0]])
    p = torch.softmax(logits(z, k > 0, k, True), 1)
    assert torch.allclose(p[0], p[1])
    assert torch.allclose(p[:, 1], torch.sigmoid(z[:, 1]))
    assert not p[:, 3].any()


def test_gate_ranking_does_not_count_ties_as_wins():
    pytest.importorskip("torch")
    from g52_audit import auc

    assert auc(np.array([1, 2]), np.array([1, 3])) == 0.375
    assert auc(np.array([]), np.array([1])) is None


def test_fixed_and_learned_are_distinct_interventions():
    from g52_isolate import command as isolated

    cmd, env = isolated("fixed_only", "Ironclad", 42)
    other, alt = isolated("learned_only", "Ironclad", 42)
    assert cmd == other == command("tuned52", "Ironclad", 42)[0]
    assert {k for k in env if alt[k] != env[k]} == {"SPIRE_RELATION"}
    assert env["SPIRE_GATE52"] == "1"
    inner, on = isolated("internal", "Ironclad", 42)
    control, off = isolated("internal_off", "Ironclad", 42)
    assert inner == control and inner[1] == cmd[1] and inner[2] != cmd[2]
    assert {k for k in on if off[k] != on[k]} == {"SPIRE_RELATION"}
