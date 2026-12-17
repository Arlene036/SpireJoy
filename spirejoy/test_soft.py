"""Draft-only temperature initialization, data lineage, and video-motivated audits."""

from copy import deepcopy

import pytest

from soft_fit import SCALE, check
from soft_trial import check_panel
from soft_window import markers, summarize
from test_v8 import fake_row
from test_video_rules import event, fight, game, strike


def test_projection_only_at_reward_and_gradient_route(monkeypatch):
    torch = pytest.importorskip("torch")
    import v8_model as v

    torch.set_num_threads(1)
    monkeypatch.setattr(
        v, "read_policy", lambda _: (v.N.E2ENet(v.N.NetConfig(n_layers=4), seed=55), {})
    )
    net = v.Joint()
    draft = fake_row(False)
    other = dict(draft, dtype=14)
    b = v.pack([v.array(draft), v.array(other)])
    combat = v.pack([v.array(fake_row(True))])
    original = net(b, False)
    battle = net(combat, True)[0]
    net.draft_out = deepcopy(net.base.head_ooc.out)
    for p in net.draft_out.parameters():
        p.detach().div_(SCALE)
    z, vpred, hidden = net(b, False)
    torch.testing.assert_close(z[0] * SCALE, original[0][0])
    torch.testing.assert_close(z[1], original[0][1])
    torch.testing.assert_close(battle, net(combat, True)[0])
    torch.testing.assert_close(vpred, original[1])
    torch.testing.assert_close(hidden, original[2])
    assert z.argmax(-1).tolist() == original[0].argmax(-1).tolist()
    z[0, 0].backward()
    assert net.draft_out.weight.grad.abs().sum() > 0
    assert net.base.head_ooc.out.weight.grad.abs().sum() == 0
    assert net.base.head_ooc.opt.weight.grad.abs().sum() > 0


def test_manifest_must_include_every_projection_and_trajectory(tmp_path):
    import json

    import soft_fit
    from v9_collect import ROLES, digest

    check_panel()
    files = [tmp_path / f"actor{k}" for k in range(3)]
    for i, p in enumerate(files):
        p.write_text(str(i))
    from unittest.mock import patch

    with patch.object(soft_fit, "ACTOR", files[0]):
        (tmp_path / "config.json").write_text(
            json.dumps(["eval", digest(files[0]), *map(digest, files), [5]])
        )
        for role in ROLES:
            (tmp_path / f"{role}-5.gz").touch()
        assert check(tmp_path, files, [5], "eval")[-1] == digest(files[-1])
        with pytest.raises(ValueError):
            check(tmp_path, files[:2], [5], "eval")
        files[-1].write_text("replacement")
        with pytest.raises(ValueError):
            check(tmp_path, files, [5], "eval")


def chain(t, kind="discard", auto=False, spent=False):
    entries = [
        event(t, "play", 1, "a", False, 0),
        event(t, "draw", 2, "b", False),
        event(t, kind, 2 if auto else 3),
        event(t, "finish", 1, "a"),
        event(t, "play", 2, "b", auto, 0),
        event(t, "hit", 5, 10, 6, True),
        event(t, "finish", 2, "b"),
    ]
    for e in entries:
        e[1] = 3
    if spent:
        entries[3][1] = 0
    return entries


def test_draw_to_realized_output_without_counting_spam():
    group = chain(2, auto=True)
    r = markers(fight(*group))
    assert (2, "linked") in r and (2, "automatic") in r and (2, "positive") in r
    assert (2, "positive") not in markers(fight(*chain(2, spent=True)))
    assert (2, "linked") in markers(fight(*chain(2, kind="burn")))
    for pos, value in [
        (1, event(2, "draw", 2, "b", True)),
        (2, event(2, "burn", 1)),
        (5, event(2, "hit", 5, 10, 10, True)),
    ]:
        other = chain(2)
        other[pos] = value
        assert (2, "linked") not in markers(fight(*other))
    assert (2, "linked") not in markers(
        fight(*group[:4], event(2, "enemy"), *group[4:])
    )
    assert (3, "linked") not in markers(fight(*group[:4], *strike(3, 2, 10)))
    assert not summarize(game(fight(*group)))["linked_repeat"]
    two = game(fight(*group, *chain(3)))
    assert summarize(two)["positive_repeat"]
    assert not summarize(dict(two, won=False))


def test_delivery_requires_matching_projections(tmp_path):
    import json

    from soft_fit import actor_files
    from soft_play import REFERENCE, command
    from v9_collect import digest

    trio = actor_files(tmp_path)
    for i, p in enumerate(trio):
        p.write_text(str(i))
    doc = {"actors": list(map(digest, trio)), "reference": digest(REFERENCE)}
    (tmp_path / "summary.json").write_text(json.dumps(doc))
    assert command(tmp_path, "Silent", 7)[-2:] == ["--draft", str(trio[-1])]
    with pytest.raises(ValueError):
        command(tmp_path, "Silent", -1)
    trio[-1].write_text("other draft")
    with pytest.raises(ValueError, match="policy weight"):
        command(tmp_path, "Ironclad", 9)


def test_paired_interaction():
    from soft_report import interaction
    from v9_collect import ROLES

    def panel(n):
        return {k: [{"win": 1, "high": int(i < n)} for i in range(4)] for k in ROLES}

    arms = {
        "cold_win": panel(2),
        "cold_pulse": panel(1),
        "soft_win": panel(2),
        "soft_pulse": panel(3),
    }
    result = interaction(arms)
    assert result["win"]["mean"] == 0 and result["high"]["mean"] == 0.5
    assert result["win"]["interval"] == [0.0, 0.0]


def test_low_probability_counts_are_relative_to_reference():
    import numpy as np

    from soft_probe import probabilities

    logits = np.array([400.0, 450.0, 500.0])
    p = probabilities(logits / SCALE)
    assert np.isclose(p.sum(), 1) and np.isfinite(p).all()
    assert p.argmax() == probabilities(logits).argmax()
    assert p[0] > probabilities(logits)[0]


def test_margins_ignore_temperature_and_shared_offsets():
    import numpy as np

    from soft_report import draft_margins

    y = np.array([[[1.0, 0.2], [1.0, 0.6], [1.0, 0.3]]] * 4)
    parent = np.array([8.0, 4.0, 0.0])
    z = {
        "parent": parent,
        "cold_win": parent,
        "cold_pulse": parent + 4,
        "binary": parent / SCALE,
        "rules": np.array([1.0, 2.0, 0.0]),
    }
    result = draft_margins([("Silent", 0, y, z)])
    for k in ("cold_win", "cold_pulse", "binary"):
        assert result[k]["median_absolute_shift"] == 0
        assert result[k]["chosen_alternative"] == result[k]["narrowed"] == 0
    assert result["rules"]["median_initial_gap"] == 0.5
    assert result["rules"]["chosen_alternative"] == result["rules"]["overtook"] == 1
    assert draft_margins([])["rules"]["median_initial_gap"] is None


def test_published_counts_and_pairs():
    import json
    from pathlib import Path

    from soft_trial import ARMS, PROBE

    path = Path("results/soft.json")
    if not path.exists():
        pytest.skip("no aggregate yet")
    d = json.loads(path.read_text())
    for mode in ("soft", "cold"):
        w, p = (d["training"][mode + "_" + k] for k in ("win", "pulse"))
        assert w["training"] == p["training"]
        assert (w["alpha"], p["alpha"]) == (0, 0.8)
        assert w["training"]["menus"] == 64
        assert w["training"]["options"] == w["training"]["suffixes"]
    for arm in ARMS:
        assert d["actors"][arm] == d["training"][arm]["actors"]
        assert len(d["actors"][arm]) == 3
    for role in d["roles"].values():
        for r in role["policies"].values():
            assert 0 <= r["proxy_high"] <= r["wins"] <= r["starts"] == len(PROBE)
            for c, lim in [("wins", r["wins"]), ("high", r["proxy_high"])]:
                obs = r["window"][c]
                assert (
                    0
                    <= obs.get("positive", 0)
                    <= obs.get("linked", 0)
                    <= obs.get("processed", 0)
                    <= lim
                )
                assert obs.get("positive_repeat", 0) <= obs.get("positive", 0)
            assert all(0 <= took <= seen for took, seen in r["observed_only"].values())
    for sample in d["pairs"].values():
        for key, field in (("win", "wins"), ("high", "proxy_high")):
            delta = sum(
                r["policies"][sample["to"]][field]
                - r["policies"][sample["from"]][field]
                for r in d["roles"].values()
            )
            assert sample["pooled"][key]["mean"] == pytest.approx(
                delta / (len(PROBE) * 2)
            )
