"""Matched actors, paired effects, and no terminal leakage."""

import json
from pathlib import Path

import pytest

from g41_play import fights


def test_combat_labels_replay_only_actual_clear():
    event = [1, 2]
    g = {
        "bosses": {"0": {"events": [event], "observed": [5], "cleared": True}},
        "combat_panel": [
            [1, 0, 1, 0, 1, [[0, False, [], []], [1, True, [event], [5]]]]
        ],
    }
    assert [r["value"] for r in fights(g)[1][1]] == [0.0, 1.0]
    g["bosses"]["0"]["cleared"] = False
    with pytest.raises(ValueError, match="combat sweep"):
        fights(g)


def test_same_openings_and_all_legal_draft_options():
    from g41_eval import OPENINGS, jobs

    assert len(set(OPENINGS)) == len(OPENINGS) == 2000
    assert [j[1:] for j in jobs("strict41")] == [j[1:] for j in jobs("hold41")]
    pytest.importorskip("torch")
    import numpy as np

    from g41_train import verify_pair

    sample = (
        {"hero": "Silent"},
        [
            {
                "a": 1,
                "n_classes": 2,
                "index": 4,
                "branches": [{"joy": 0.1}, {"joy": 0.3}],
                "logits": np.array([0.4, 0.5]),
            }
        ],
    )
    verify_pair([sample], [sample])
    with pytest.raises(ValueError, match="suffix"):
        verify_pair(
            [sample], [(sample[0], [dict(sample[1][0], branches=[{"joy": 0.1}])])]
        )


def test_fade_ends_in_exact_terminal_objective():
    pytest.importorskip("torch")
    from g31_fresh import suppress_victory
    from g41_train import shaped, strength
    from joyrm.scratch27 import reward

    assert strength("shared", 64) == strength("hold", 128) == 1
    assert strength("fade", 80) == 0.5 and strength("fade", 95) > 0
    assert all(strength("fade", k) == 0 for k in range(96, 129))
    r = {"joy": 0.25, "won": 1, "acts": 3, "cleared": 17}
    b = dict(r, won=0, acts=0, cleared=3)
    main = [(r, [{"branches": [b, r]}])]
    assert shaped(main, 0) == main
    pre = suppress_victory(main)[0]
    assert reward(pre[0], "joint") == 0.125
    assert all(reward(x, "joint") == 0.125 for x in pre[1][0]["branches"])
    a, m = shaped(main, 1)[0]
    assert reward(a, "joint") == 1.625
    assert reward(m[0]["branches"][0], "joint") == pytest.approx(0.275)
    assert r["joy"] == 0.25 and r["won"] == 1
    assert reward(r, "joint") == 0.625


def test_projection_has_graph_direction_when_policy_is_evaluated_off():
    pytest.importorskip("torch")
    from g41_fixed import graph_direction

    m = {0: {"edge": 0, "p": 0.10}, 1: {"edge": 0.5, "p": 0.24}}
    out = graph_direction([m])
    assert out[0][0] == {"edge": 0.5, "p": 0.10} and m[0]["edge"] == 0


def test_frozen_provenance_and_counts():
    data = json.loads(Path("results/graph41.json").read_text())
    root = json.loads(Path("results/graph40-restart.json").read_text())
    for a, b in (("victory41", "random40"), ("joy41", "joy40"), ("strict41", "two40")):
        assert data["locks"][a]["model"] == root["locks"][b]["model"]
    assert (
        data["train"]["fade"]["protocol"]["adam"]
        == data["train"]["hold"]["protocol"]["adam"]
    )
    assert len({v["model"]["edges"] for v in data["locks"].values()}) == 1
    for by_hero in data["cells"].values():
        for h in ("Ironclad", "Silent"):
            c = by_hero[h]
            assert (
                0
                <= c["high"]
                <= c["wins"]
                <= c["act2"]
                <= c["act1"]
                <= c["runs"]
                == 2000
            )


def test_graph_association_ignores_skip_and_fixed_card_popularity():
    import numpy as np

    from g41_context import partial

    menus = [{"opts": [(17, 10), (17, 11), (18, 0)]}] * 2
    graph = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
    prior = [{0: {"raw": np.zeros(3)}, 1: {"edge": f}} for f in graph]
    current = [
        {0: {"raw": np.array([4.0, 0.0, -100.0]) + 2 * f}, 1: {"edge": f}}
        for f in graph
    ]
    assert partial(menus, prior, current)["after_card_effect"] == pytest.approx(2.0)
    from g41_graph import changed

    seq = [[1, 4, menus[0]["opts"], 0, []]]
    assert not changed(seq, seq)
    assert changed(seq, [[1, 4, menus[0]["opts"], 1, []]])
    with pytest.raises(ValueError, match="drift"):
        changed(seq, [[1, 5, menus[0]["opts"], 1, []]])
