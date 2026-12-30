"""The primary contrast changes order while preserving training exposure."""

import gzip
import json
from collections import Counter

import numpy as np
import pytest

from g26_eval import HEROES
from g96_handoff import contrast
from g96_play import ARMS, KEYS, TEST
from g96_schedule import INFO, NEW, planfile, positions, shuffled, signature
from v8_collect import digest


def test_prespecified():
    assert len(set(TEST)) == len(TEST) == 1000
    assert len(ARMS) == 11
    assert ARMS["off"].graph == 0 and ARMS["boost"].graph == 4
    assert set(KEYS) == {"practice", "binary", *NEW}
    assert ARMS["mixed"]._replace(arm="full") == ARMS["full"]
    assert ARMS["binary"].horizon == ARMS["practice"].horizon == ARMS["full"].horizon


@pytest.mark.parametrize("h", HEROES)
def test_scheduling(h):
    order = shuffled(h)
    assert sorted(order) == list(range(64))
    assert sum(i != j for i, j in enumerate(order)) >= 48
    assert all(signature(i, h) == signature(j, h) for i, j in enumerate(order))
    assert len({signature(i, h) for i in order}) > 1


def test_cut_before_choice():
    acts = [
        [9, 1, 2],
        [10, 2, 4],
        [1, 0, 1],
        [10, 0, 4],
        [1, 1, 3],
        [2, 0, 2],
        [1, 1, 2],
    ]
    r = {
        "opening": 9,
        "hero": HEROES[0],
        "best": {
            "gates": [
                [0, 2, 21, None, None],
                [3, 3, 33, None, None],
                [4, 3, 45, 4, "boss"],
            ],
            "actions": acts,
        },
    }
    q = positions(r)
    assert [x[2] for x in q] == ["middle", "late", "lead2"]
    assert [x[3] for x in q] == [acts[:1], acts[:3], acts[:4]]
    acts[-1][1] = 0
    assert positions(r) == q


def test_frozen_inputs():
    info = json.loads(INFO.read_text())

    def unpack(k):
        p = planfile(k)
        assert digest(p) == info["plans"][k]
        return json.loads(gzip.decompress(p.read_bytes()))

    x, y = map(unpack, NEW)
    assert x[:64] == y[:64] and len(x) == len(y) == 128

    def visits(plan):
        result = Counter()
        for i, b in enumerate(plan[64:]):
            assert len(b) == len({r[1] for r in b}) == 16
            for j, (h, s, kind, actions, sweep) in enumerate(b):
                assert s not in TEST
                assert (kind in ("lead1", "lead2")) == (sweep == "1,2")
                if j % 8 >= 5:
                    raw = (j % 8 - (i + 3 * (j // 8))) % 8 < 1 + i // 16
                    result[h, s, kind, json.dumps(actions), raw] += 1
        assert len(result) == 384 and set(result.values()) == {1}
        return result

    assert visits(x) == visits(y)
    for i in range(64):
        for h in HEROES:
            off = 8 * HEROES.index(h)
            assert x[i + 64][off : off + 5] == y[i + 64][off : off + 5]
            assert (
                x[i + 64][off + 5 : off + 8]
                == y[64 + shuffled(h)[i]][off + 5 : off + 8]
            )


def test_handoff():
    c = contrast({"reference": 2, "build": 3, "combat": 6, "both": 8})
    assert c == {"build": 1.5, "combat": 4.5, "joint": 6, "interaction": 1}


def test_graph_direction():
    pytest.importorskip("torch")
    from g96_graph import contrasts

    assert contrasts(np.array([1, 1]), np.array([1, 0])) is None
    assert contrasts(np.array([1, 2]), np.array([1, 0])) == -1
    assert contrasts(np.array([2, 1, 1]), np.array([1, 0, 1])) == 0.5


def test_menu_temperature_diagnostic():
    pytest.importorskip("torch")
    from g96_report import by_act

    x = [[0.0, j, 0, 0, 0, 0] for j in (0.2, 0.2, 0.6)]
    obs = {
        "phase": "late",
        "act": 3,
        "hero": "Silent",
        "kinds": [17, 17, 18],
        "values": [[1, 1, 1, 1, 1, 1]] * 3 + x * 3,
    }
    d = by_act([{"outcomes": [obs]}], "Silent")
    assert d["3"]["counts"]["near_uniform"] == 1
    assert d["3"]["medians"] == [0, 0, 0, 0]
    assert d["2"]["medians"] is None


def test_fit_two_streams_and_measure_third():
    from g96_targets import teacher, validate

    trials = np.zeros((3, 2, 6))
    trials[:, 0, 1] = 0.03
    trials[:, 1, 3] = 0.2
    standard, sharp, linked, uniform = validate(trials)
    assert sharp[0] > standard[0] > uniform[0] > linked[0]
    assert sharp[3] < standard[3] < uniform[3] < linked[3]
    with pytest.raises(ValueError):
        teacher(trials, "standard")
    trials[:, :, 1] = 0
    trials[0, 0, 1] = 1
    # Only the held nonzero fold can contribute. Its fit sees two ties.
    assert validate(trials)[1, 1] == pytest.approx(1 / 6)


def test_draft_without_skip_and_special_action():
    pytest.importorskip("torch")
    from g96_graph import valid_reward

    assert valid_reward([17, 17, 17, 17, 17])
    assert valid_reward([17, 17, 17, 18, 19])
    assert not valid_reward([17, 17, 18, 18])
    assert not valid_reward([1, 2])
