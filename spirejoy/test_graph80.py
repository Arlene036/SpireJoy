"""Verify the training contrast, the search intervention and replay alignment."""

import numpy as np
import pytest


def test_factorial():
    from g80_play import ARMS, TEST, folder
    from g80_search import DEV

    assert len(TEST) == len(set(TEST)) == 1000
    assert set(TEST).isdisjoint(DEV)
    for old, new in (("prior", "rerank"), ("restore", "strict")):
        a, b = ARMS[old], ARMS[new]
        assert a.horizon == "old" and b.horizon == "safe"
        assert folder(a) == folder(b)
        assert a._replace(horizon="safe") == b
    assert folder(ARMS["prior"]) != folder(ARMS["strict"])


def test_search_switch(monkeypatch, tmp_path):
    import g80_safe as s

    monkeypatch.setattr(
        s,
        "screen",
        lambda *args: ([None], {"SPIRE_BLIND51": "3,4,30,110,130,150,33,4"}),
    )
    cmd, a = s.configured(tmp_path, "Silent", 1, 1, "safe", "unit")
    assert cmd[0] == s.BIN and a["SPIRE_BLIND51"] == "3,4,30,110,130,150,39,4"
    with pytest.raises(ValueError):
        s.configured(tmp_path, "Silent", 1, 1, "unknown", "unit")


def test_same_menu_intervention():
    from g80_match import paired

    row = {
        k: np.zeros(1)
        for k in (
            "index",
            "dtype",
            "cat",
            "cont",
            "sec",
            "tok_flags",
            "cls_tok",
            "cls_kind",
            "pool_tok",
            "pool_vid",
            "pool_w",
        )
    }
    row["logits"] = np.array([-9.0, 0.0])
    after = dict(row, logits=np.array([-3.0, 0.0]))
    first = [[-108, 0]] * 3
    second = [[-36, 0]] * 3
    hit = np.array([True, False])
    check = paired(row, after, first, second, hit, 2)
    assert check["sampled_p"] < check["new_p"] < check["raw_p"] == 0.5
    assert check["eligible"] and not check["top_changed"]
    with pytest.raises(ValueError, match="unexpected treatment"):
        paired(row, after, first, second, hit, 3)
    with pytest.raises(ValueError, match="changed state"):
        paired(row, dict(after, cat=np.ones(1)), first, second, hit, 2)
    with pytest.raises(ValueError, match="unassisted logits"):
        paired(row, row, first, second, hit, 2)


def test_strict_scratch():
    from unittest.mock import patch

    torch = pytest.importorskip("torch")
    from g73_policy import value
    from g79_policy import training_data
    from g80_fresh import birth, schedule
    from g80_play import TEST

    plan = schedule()
    assert len(plan) == 128 and all(len(batch) == 16 for batch in plan)
    assert set(TEST).isdisjoint(r[1] for batch in plan for r in batch)
    with patch.object(torch, "load", side_effect=AssertionError("checkpoint load")):
        a = birth("strict")
        b = birth("win")
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    example = [({"joy": 0.4, "won": 0, "acts": 2, "cleared": 10}, [])]
    assert value(training_data(example, "strict")[0][0], "full") == 0.2
    assert value(training_data(example, "full")[0][0], "full") == 1.2


@pytest.mark.parametrize("second, expected", [([0, 1], 1), ([1, 0], -1)])
def test_repeatability(second, expected):
    from g80_repeat import measure, summarize

    # The first trial always prefers option two. W is zero for both.
    trials = [[0, t, 0, 0, 0, 0] for t in (0, 1, *second)]
    row = {"options": 2, "kinds": [17, 18], "phase": "draft", "values": trials}
    metrics = summarize([measure(row)] * 2)
    assert metrics["W"] is None
    assert metrics["J"] == metrics["strict"] == [expected] * 3
    with pytest.raises(ValueError):
        measure(dict(row, values=trials[:-1]))
