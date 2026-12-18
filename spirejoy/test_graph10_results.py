"""Reconcile training, fixed-menu interventions, observed play and paired denominators."""

import json
from pathlib import Path

import pytest

from g10_run import ARMS, KEYS, TEST
from g10_sim import COMPARISONS


def report(suffix=""):
    return json.loads(
        (Path(__file__).with_name("results") / f"graph10{suffix}.json").read_text()
    )


def test_same_parent_real_gradient():
    r = report()
    assert r["arms"] == ARMS and r["plan"]["panel"] == TEST
    t = r["train"]
    assert len({v["start"] for v in t.values()}) == 1
    assert len({v["sample"] for v in t.values()}) == 1
    for name, v in t.items():
        assert v["payment"] == ("W" if name in ("win9", "binary10") else "JoyRM16")
        assert v["data"] == t["win9"]["data"] and not v.get("tail")
        history = v["history"]
        assert len(history) == 5 and history[0]["max_log_error"] < 0.003
        if not name.endswith("10"):
            continue
        assert history[0]["usage"]["early_only"] == 0
        assert history[-1]["usage"]["early_only"] > 0
        assert all(step["edge_ppo_grad"] > 0 for step in history[:-1])
        assert all(step["usage"]["linked"] == 1072 for step in history)
    assert t["strong10"]["history"][0]["edge_ppo_grad"] == pytest.approx(
        2 * t["early10"]["history"][0]["edge_ppo_grad"]
    )


def test_paired_context_and_direction():
    probe = report("-probe")
    direction = report("-direction")
    context = report("-context")
    for k, v in probe["verified"].items():
        for h, r in v.items():
            assert max(r["max_abs"]) < 0.003
            if k in direction:
                row = direction[k][h]["1"]
                assert row["positive"] == context[h][k]["visible"]["positive"]
                assert row["changes"] <= row["eligible"] <= probe["roles"][h]["linked"]
                assert direction[k][h]["0"]["changes"] == 0
                assert row["away"] + row["toward"] <= row["n"]
    assert sum(v["early"]["visible"]["n"] for v in context.values()) == 425


def test_paired_rates_and_reconciliation():
    result = report()
    use = report("-use")
    assert set(result["cells"]) == set(use) == set(KEYS)
    for k, heroes in result["cells"].items():
        for h, v in heroes.items():
            assert v["runs"] == len(TEST)
            assert v["caps"] == 0
            assert set(v["picks"]) == set(result["community"][h])
            m = use[k][h]
            assert (
                0
                <= m["with_comparison"]
                <= m["later"]
                <= m["grant"]
                <= m["boss"]
                == 2 * v["wins"]
            )
            assert m.get("changed_menus", 0) == v["local"]["changed"]
            assert 0 <= v["high"] <= v["wins"] == m["wins"] <= m["starts"] == len(TEST)
            for group in ("all", "changed"):
                counts = [
                    m.get(group + "_" + u, 0)
                    for u in (
                        "with_link",
                        "retained",
                        "both",
                        "relay",
                        "paid",
                        "repeat",
                    )
                ]
                assert counts == sorted(counts, reverse=True)
                assert counts[1] <= v["wins"]

    def avg(k):
        items = list(result["cells"][k].values())
        return sum(v["high"] for v in items) / sum(v["runs"] for v in items)

    assert set(COMPARISONS) == set(result["paired"]["all"])
    for key, v in result["paired"]["all"].items():
        a, b = key.split("-")
        assert v[2][0] == pytest.approx(avg(a) - avg(b))


def test_switch_at_first_difference():
    from g10_pairs import PAIRS

    v = report()
    p = report("-pairs")
    for x, y in PAIRS:
        for h, m in p[x + "-" + y].items():
            assert m["changed"] == sum(
                m.get(t, 0) for t in ("card_card", "skip_card", "card_skip")
            )
            assert m["starts"] == len(TEST)
            for k, col in [("win", "wins"), ("high", "high")]:
                assert (
                    m[k + "_only_on"] - m[k + "_only_off"]
                    == v["cells"][x][h][col] - v["cells"][y][h][col]
                )
            for arm in ["on", "off"]:
                assert m["paid_" + arm] <= m["linked_" + arm] <= m["changed"]
