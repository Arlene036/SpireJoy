import gzip
import json
from itertools import combinations
from statistics import mean

import numpy as np
import pytest

from horizon_audit import compare
from horizon_choices import render
from horizon_collect import matched
from horizon_reward import bonus, engine, repeated, split


def test_terminal_only():
    assert bonus(False, 0, [1, 1]) == 0
    assert bonus(True, 0.8, [1, 1]) == pytest.approx(0.9)
    assert bonus(True, 0.5, [1, 0, 0, 0]) == 0.5
    assert engine({"events": [[0, [1, 1, 1, ["draw", 2, "unnamed", False]]]]}) == 0
    with pytest.raises(ValueError):
        bonus(False, 0.3, [])
    with pytest.raises(ValueError):
        repeated([0.2, np.nan])


def test_no_bonus_for_prolonging_an_isolated_success():
    for xs in ([1, 1, 1], [0.1, 0.4, 0.7, 0.3], [0.1, 0.1, 0.1, 0.7]):
        assert repeated(xs) == pytest.approx(
            mean(min(x, y) for x, y in combinations(xs, 2))
        )
        assert repeated([*xs, 0]) < repeated(xs)
        assert repeated(reversed_list := list(reversed(xs))) == pytest.approx(
            repeated(xs)
        )
        assert bonus(True, 1, reversed_list) == 1


def test_disjoint():
    g = {"suffix": [3, 4, 5], "bosses": {"3": 4, "4": 5}}
    assert split(g) == ([3], [4, 5])
    with pytest.raises(ValueError):
        split(dict(g, suffix=[4, 5, 2]))


def test_fair_comparisons():
    grid = np.zeros((4, 2, 5))
    grid[:, 0, 0] = [0.1, 0.1, 0.1, 0.1]
    grid[:, 0, 1] = [0.2, 0, 0, 0.2]
    grid[:, 1, 1] = [0, 0.3, 0, 0]
    grid[3] = np.nan
    c = compare(grid)
    assert c["eligible"] == 3
    assert c["first_informative"] == 3
    assert c["last_informative"] == c["matched"] == 1
    assert c["first_matched"] == 1
    assert c["last_matched"] == 0


def test_parity(tmp_path):
    new, old = [tmp_path / (k + ".gz") for k in ("new", "old")]
    for path in (new, old):
        for ext in (".bin", ".bin.h"):
            path.with_suffix(ext).write_bytes(b"same")
    raw = {"won": False, "bosses": {}}
    old.write_bytes(gzip.compress(json.dumps(raw).encode()))
    new.write_bytes(gzip.compress(json.dumps(dict(raw, suffix=[])).encode()))
    assert matched(new, old) == [dict(raw, suffix=[])]
    new.with_suffix(".bin.h").write_bytes(b"other")
    with pytest.raises(ValueError):
        matched(new, old)


def test_local_menu():
    html = render([{"text": "</script>"}])
    assert "Horizon" in html and "__MENUS__" not in html
    assert 'value="finale"' in html and '"text":"</script>' not in html


def test_bonus_resolution():
    from horizon_audit import resolution

    clean = np.array([[[1, 0.7, 0.7], [1, 0.6, 0.8]]] * 4)
    c = resolution([clean, np.zeros_like(clean)])
    assert c["all_won"] == c["all_lost"] == 1
    assert c["win_tied"] == 2 and c["reversed"] == 1
    assert c["rules_disagree"] == 1 and c["no_signal"] == 1


def test_omitted_stream_and_ties():
    from horizon_transfer import preference

    y = np.ones((4, 2, 4))
    y[:3, 0, 1:] = 0
    y[3, 1, 1:] = 0
    out = preference(y)
    assert out["win"]["unique"] == 0 and out["win"]["finale"] == 0
    assert out["finale"]["unique"] == 4
    # Three gains of 1/2 and one loss of 1/2 when the outlier is held out.
    assert out["finale"]["finale"] == 1
    with pytest.raises(ValueError):
        preference(y[:3])
