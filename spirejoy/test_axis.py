from axis_fit import disable_ranking
from axis_probe import audit, boundaries, compare, windows
from test_video_rules import event, fight, strike


def test_remove_only_pair_and_keep_grad_samples():
    first = {"route": 0, "pair": object(), "adv": object(), "action": object()}
    second = {"route": 1, "action": object()}
    plain = disable_ranking([first, second])
    assert plain == [{k: v for k, v in first.items() if k != "pair"}, second]
    assert "pair" in first


def supply(t, src="supplier", generated=False, after=0):
    return [
        event(t, "play", 10 + t, src, False, 0),
        *([event(t, "gen", t, "card", "hand", False)] if generated else []),
        event(t, "draw", t, "card", False),
        event(t, "finish", 10 + t, src),
        *strike(t, t, 10, after)[1:],
    ]


def match(*events):
    return {"won": True, "bosses": {"1": fight(*events)}}


def test_distinct_target_or_healing_is_not_a_new_bar():
    assert not windows(fight(*supply(1, after=2), *supply(2)))
    b = supply(2)
    b[-2][-1][1] = 101
    assert not windows(fight(*supply(1), *b))
    g = match(*supply(1, after=-99), *supply(2))
    ((_, _, a, b),) = boundaries(g)
    assert compare(a, b) == ({("supplier", "card")}, [10, 10])
    assert a["total"] == b["total"] == 10
    assert audit([g, {"won": False}])["repeat"] == 1


def test_exclude_generated_and_no_cross_game_self_comparison():
    g = match(*supply(1), *supply(2, generated=True))
    alt = match(*supply(1, "different"), *supply(2, "different"))
    assert audit([g])["cross_trials"] == 0
    assert audit([g, alt])["repeat"] == 2
    assert audit([g, alt], True)["repeat"] == 1
    assert audit([g, alt])["cross_trials"] == 2
    assert audit([g, alt])["cross"] == 0
    assert audit([alt, alt])["cross"] == 2


def test_nonadjacent_repeat_is_not_counted_twice():
    g = match(*supply(1), *supply(2, "other"), *supply(3))
    assert audit([g])["matched"] == 0
    assert audit([g])["transitions"] == 2
    assert compare(
        {"edges": {"x", "y"}, "parts": [({"x", "y"}, 8)]},
        {"edges": {"x", "y"}, "parts": [({"x", "y"}, 5)]},
    )[1] == [8, 5]


def test_render_filter(monkeypatch):
    import axis_views
    import horizon_review

    saved = {}
    monkeypatch.setattr(horizon_review, "generate", lambda **kw: saved.update(kw))
    axis_views.review()
    s = saved["template"]
    assert s.count('value="wave"') == 1 and s.count('value="kept"') == 1
    assert "wave:a.waves.length>0" in s and "g.waves.length" in s
