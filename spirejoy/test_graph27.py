import json
from pathlib import Path

import pytest

from g27_build import BIN
from g27_eval import TEST
from g27_rollout import PRE, collect
from joyrm.scratch27 import evaluate, fight, reward, stage
from test_graph26 import attack, battle


def test_plain_repetition_does_not_pay_and_live_transfer_required():
    assert fight(battle(attack() + attack()))["reuse"] == 0
    cause = [
        ["draw", 2, "Y", True],
        ["play", 2, "Y", False],
        ["draw", 1, "A", False],
        ["finish", 2],
    ]
    assert fight(battle(attack() + cause + attack()[1:]))["reuse"] == 0.25
    assert fight(battle(attack() + cause + attack(amount=0)[1:]))["reuse"] == 0
    assert fight(battle(attack() + cause))["reuse"] == 0
    late = battle(attack() + cause + attack()[1:])
    for _, e in late["events"][5:]:
        e[0] = 9
    assert fight(late)["reuse"] == 0


def test_milestone_order_and_no_end_game_shortcut():
    b = dict(battle(attack()), act=1, room="boss", cleared=True)
    g = {"bosses": {"1": b, "2": dict(b, act=2, cleared=False)}, "won": False}
    x = evaluate(g)
    assert x["acts"] == x["cleared"] == 1
    assert evaluate({**g, "hp": 999, "deck": ["A"] * 90, "kg": [2]}) == x
    assert reward(x, "win") == 0
    assert reward(x, "joint") == x["joy"] / 2
    assert reward(x, "fight") == 0.5 * (x["joy"] + 1 / 8)
    assert reward(x, "boss") == 0.5 * (x["joy"] + 0.5 / 8 + 0.25)
    assert [stage("curriculum", i) for i in range(48)] == ["fight"] * 16 + [
        "boss"
    ] * 16 + ["joint"] * 16
    assert all(stage("strict", i) == "joint" for i in range(48))
    with pytest.raises(ValueError):
        evaluate({"bosses": {0: b, 1: battle(attack())}, "won": 0})
    with pytest.raises(ValueError):
        evaluate({"bosses": {0: dict(b, cleared=False), 1: b}, "won": 0})


def test_swept_policy_gradient_matches_expected_return():
    torch = pytest.importorskip("torch")
    from g27_train import center

    logits = torch.tensor([[0.2, -1.1, 2.0, 0.3]], requires_grad=True)
    old = logits.detach().softmax(1)
    q = torch.tensor([[0.2, 0.8, 0.7, 0.0]])
    a = center(q, old)
    assert float((old * a).sum().abs()) < 1e-6
    p = logits.softmax(1)
    ratio = p / old
    l = -(old * torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)).sum()
    l.backward()
    assert torch.allclose(logits.grad, -old * a, atol=1e-6)


def test_openings_disjoint():
    from g26_eval import TEST as older
    from g27_cross import BLOCK

    assert len({*TEST, *BLOCK, *older}) == 3000
    assert not {*TEST, *BLOCK}.intersection(range(117100000, 117100384))


@pytest.mark.skipif(
    not BIN.is_file() or not PRE.exists(), reason="requires local self-play artifacts"
)
def test_same_state_all_legal_and_natural_decisions_unchanged(tmp_path):
    for h in ("Ironclad", "Silent"):
        regular, g = collect(PRE, h, 117000000, 1)
        swept, rows = collect(PRE, h, 117000000, 1, tmp_path / "rows.bin", True)
        assert swept == regular
        (menu,) = [r for r in rows if "branches" in r]
        assert len(menu["branches"]) == menu["n_classes"]
        assert 18 in menu["cls_kind"]
        assert all(r["index"] < g["end"] for r in rows)
        assert all(b["cleared"] for b in list(g["bosses"].values())[:-1])


def test_published_totals_when_present():
    p = Path("results/graph27.json")
    if not p.exists():
        pytest.skip("not published")
    result = json.loads(p.read_text())
    for arm, phases in result["history"].items():
        assert len(phases) == 3
        assert all(
            x["maxerr"] < 0.0005 and x["options"] >= 2 * x["sweeps"] for x in phases
        )
        for c in result["cells"][arm].values():
            assert c["runs"] == 1000
            assert c["means"]["joy"] <= c["means"]["old"] + 1e-8
            assert c["high"] <= c["wins"] <= c["act2"] <= c["act1"]


def test_graph_experiment_interventions():
    from g27_cross import BLOCK
    from g27_graph import COEFS

    assert COEFS["blind"] == [0.0] * 10
    assert sum(COEFS["strong"]) == 2
    assert len(BLOCK) == len(set(BLOCK)) == 1000
    if not Path("results/graph27-cross.json").is_file():
        pytest.skip("no cross experiment")
    panel = json.loads(Path("results/graph27-cross.json").read_text())
    menus = json.loads(Path("results/graph27-menus.json").read_text())
    assert panel["locks"] == menus["locks"]
    for arm in COEFS:
        off = panel["locks"][arm + "-off"]["model"]
        on = panel["locks"][arm + "-on"]["model"]
        assert all(on[k] == off[k] for k in ("build", "combat"))
        assert on["edges"] != off["edges"]
    for h in ("Ironclad", "Silent"):
        m = menus[h]
        assert m["maxerr"] < 0.0005
        assert (
            m["kept_after_training"] + m["back_to_blind"]
            <= m["blind-on/changed_from_blind"]
        )
        for c in panel["cells"].values():
            d = c[h]
            assert d["graph"]["taken"] <= d["graph"]["supported"] <= d["menus"]
