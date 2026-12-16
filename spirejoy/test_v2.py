"""Regression tests for visibility, outcome labels, and paired data splits."""

import pytest

from effect_rules import load_vocab
from panel import SEEDS
from v2_env import DEV, ROLES, ROOT, TEST, load
from v2_forks import TRAIN
from v2_signal import future, stats


def test_disjoint():
    assert len(set(TEST)) == 1000
    assert not (set(TEST) & (set(DEV) | set(SEEDS) | set(TRAIN)))
    assert not (set(TRAIN) & set(DEV))


def test_no_joy_imputation():
    d = {"deck": [], "trace": [], "outcome": "lost"}
    assert stats(d)["value"] == 0
    assert not stats(d)["proxy"]
    d["outcome"] = "won"
    assert stats(d)["value"] > 0
    assert stats(d)["proxy"] == 0


def test_exposure_after_choice():
    k = next(i for i, x in load_vocab().items() if x == ("card", "ACROBATICS"))
    p = {
        "selected": 0,
        "indices": [2],
        "tokens": [[2, 32, k]],
        "kinds": [17],
        "seen": 1,
    }
    d = {"trace": [[0, None, 1, 0, "ACROBATICS", 0, "play", 1, 2, ["ACROBATICS"]]]}
    assert future(d, p) is None
    d["trace"].append([1, None, 1, 0, None, 0, "end_turn", 1, 2, ["ACROBATICS"]])
    assert future(d, p) == (0.0, 1.0)
    d["trace"].append([2, None, 1, 0, "ACROBATICS", 0, "play", 1, 2, ["ACROBATICS"]])
    assert future(d, p) == (0.5, 0.5)


def test_pilot():
    torch = pytest.importorskip("torch")
    from v2_net import Adapter
    from v2_train import restore, sample

    if not (ROOT / "local.pt").exists():
        pytest.skip("needs offline run records")
    torch.set_num_threads(1)
    net = restore("local")
    frozen = Adapter()
    for role in ROLES:
        d = load(ROOT / f"dev_base/{role}-{DEV[0]}.gz")
        for j in (0, len(d["path"]) - 1):
            p = d["path"][j]
            x = sample(d, j)
            assert 21 not in x[1]  # private draw order
            assert len(x[3]) == len(p["actions"])
            assert frozen(x)[0].argmax().item() == p["teacher"]
            logits = net(x)[0]
            assert torch.isfinite(logits).all()
            prefix = dict(
                d,
                trace=d["trace"][: p["seen"]],
                path=d["path"][: j + 1],
                outcome="unknown",
            )
            assert torch.equal(net(sample(prefix, j))[0], logits)
            empty = tuple(torch.zeros_like(t) if i == 0 else t for i, t in enumerate(x))
            assert not torch.equal(net(empty)[0], logits)


def test_feedback_preserves_zero_and_local_choice(tmp_path, monkeypatch):
    import json

    import v2_feedback
    from v2_env import store

    monkeypatch.setattr(v2_feedback, "ROOT", tmp_path)
    (tmp_path / "blend-bank.json").write_text(
        json.dumps({"alpha": ["Silent", "base", 6], "beta": ["Silent", "blend", 7]})
    )
    store(
        tmp_path / "dev_base/Silent-6.gz",
        {"path": [{"type": 10, "selected": 1, "actions": [{}, {}]}]},
    )
    a = tmp_path / "a.json"
    a.write_text(
        json.dumps(
            {
                "version": "spirejoy-v2-blend",
                "ratings": {"alpha": 0, "beta": None},
                "choices": {"alpha-0": 0},
                "notes": {},
            }
        )
    )
    data = v2_feedback.import_ratings([a])
    assert data["counts"]["Silent/base"]["scored"] == 1
    assert data["counts"]["Silent/base"]["agree"] == 0
    assert data["counts"]["Silent/blend"]["unknown"] == 1
    assert data["feedback"]["alpha"]["choices"][0] == [1, 0]


def test_feedback_scope():
    torch = pytest.importorskip("torch")
    from v2_scoped import restore_scoped
    from v2_train import sample

    if not (ROOT / "scoped.pt").exists():
        pytest.skip("requires branch weights")
    model = restore_scoped().eval()
    for role in ROLES:
        d = load(ROOT / f"dev_base/{role}-{DEV[0]}.gz")
        for j, p in enumerate(d["path"]):
            x = sample(d, j)
            if role == "Ironclad" or p["act"] != 3 or p["type"] != 10:
                assert model.gate(x).item() == 0
                assert torch.equal(model.raw(x)[0], model(x)[0])


def test_uncertainty():
    from v2_holdout import interval

    assert interval(0, 0) is None
    assert interval(70, 100)[0] < 0.70
    assert interval(80, 100)[0] > 0.70


def test_upgrade_observation():
    from v2_blind import upgrade_changes

    prev = {"floor": 37, "deck": [("SerpentFormCard", True), ("StrikeSilent", True)]}
    curr = {"floor": 40, "deck": [("SerpentFormCard", False)]}
    assert upgrade_changes(prev, curr) == ["37–40 层　群蛇形态+ 数量 1 → 0"]
    assert not upgrade_changes(curr, prev)
    assert not upgrade_changes(prev, prev)


def test_probe_counts_only_discard_then_auto():
    pytest.importorskip("torch")
    from v2_engine_probe import measure

    t = [1, "boss", 1, 100, None, 0, "choose", 50, 3, ["BACKFLIP"], 46]
    row = {"trace": [t, t], "seed": 1, "outcome": "won", "floor": 46, "deck": []}
    before = {
        "events": [],
        "n": 1,
        "gap": None,
        "changed": False,
        "granted": ["BACKFLIP"],
    }
    discard = "CardDiscarded { card: Backflip, upgraded: false }"
    auto = "CardPlayStarted { card: Backflip, auto_played: true, target: None }"
    for events, expected in [
        ([discard, auto], 1),
        ([auto, discard], 0),
        ([auto], 0),
        ([discard], 0),
    ]:
        row["evidence"] = [before, dict(before, events=events)]
        assert len(measure(row)["auto"]) == expected
