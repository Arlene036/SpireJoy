"""Reconcile training, fixed-menu interventions, observed play and paired denominators."""

import json
from pathlib import Path

import pytest

from g11_run import ARMS, COMPARISONS, TEST
from g11_use import PAIRS


def report(suffix=""):
    return json.loads(
        (Path(__file__).with_name("results") / f"graph11{suffix}.json").read_text()
    )


def test_same_parent_real_gradient():
    r = report()
    assert r["arms"] == ARMS and r["plan"]["panel"] == TEST
    t = r["train"]
    assert len({v["start"] for v in t.values()}) == 1
    assert len({v["sample"] for v in t.values()}) == 1
    assert len(TEST) == len(set(TEST)) == 128
    assert set(t) == {"joy", "win", "split", "deep", "wdeep"}
    for name, v in t.items():
        assert v["payment"] == ("W" if name in ("win", "wdeep") else "JoyRM16")
        assert v["data"] == t["joy"]["data"] and v["gain"] == 32
        assert v["history"][0]["usage"] == t["joy"]["history"][0]["usage"]
        history = v["history"]
        assert len(history) == 5 and history[0]["max_log_error"] < 0.003
        assert history[0]["usage"]["early_only"] == 0
        assert history[-1]["usage"]["early_only"] > 0
        assert all(step["edge_ppo_grad"] > 0 for step in history[:-1])
        assert all(step["usage"]["linked"] == 1072 for step in history)
        if name in ("deep", "wdeep", "split"):
            for f in ("common_ppo_grad", "direction_ppo_grad", "direction_fork_grad"):
                assert all(step[f] > 0 for step in history[:-1])
    coverage = t["joy"]["data"]["coverage"]
    for h in coverage.values():
        assert h["roots"] == 4 * h["starts"] == 128
        assert h["branches"] == 2 * h["legal"]
    assert sum(v["legal"] for v in coverage.values()) == 1030


def test_paired_context_and_direction():
    probe = report("-probe")
    parity = report("-parity")
    assert set(parity) == set(ARMS)
    for v in parity.values():
        assert set(v) == set(probe)
        for r in v.values():
            assert r["menus"] > 0 and max(r["max_abs"]) < 0.003
    for k in ("joy", "win", "deep", "wdeep", "swap", "off", "split"):
        for name, expected in [("gap", 425), ("opposite", 213)]:
            items = [v["context"][k][name] for v in probe.values()]
            assert sum(x["n"] for x in items) == expected
            for x in items:
                assert 0 <= x["positive"] <= x["n"]
                if name == "opposite":
                    assert x["positive"] + x["negative"] <= x["n"]
                    assert x["when_held_needs_offer"] <= x["n"]
                    assert x["when_offer_needs_held"] <= x["n"]


def test_paired_rates_and_reconciliation():
    result = report()
    use = report("-use")
    assert set(result["cells"]) == set(use) == set(ARMS)
    for k, heroes in result["cells"].items():
        for h, v in heroes.items():
            assert v["runs"] == len(TEST)
            assert v["caps"] == 0
            assert set(v["picks"]) == set(result["community"][h])
            m = use[k][h]
            assert m["fights"] == 2 * v["wins"]
            assert m["all_menus"] == v["local"]["menus"]
            assert (
                m.get("changed_linked", 0)
                <= m.get("changed_takes", 0)
                <= m.get("changed_menus", 0)
                <= m["all_menus"]
            )
            assert m.get("changed_menus", 0) == v["local"]["changed"]
            assert 0 <= v["high"] <= v["wins"] == m["wins"] <= m["starts"] == len(TEST)
            assert m["high"] == v["high"]
            for prefix in ("", "high_"):
                assert (
                    m.get(prefix + "fights", 0) == 2 * v["high" if prefix else "wins"]
                )
                for sequence in [
                    ("same_original", "draw_return", "draw_same_turn"),
                    ("same_name", "different_originals"),
                    ("multi_hit",),
                ]:
                    seq = [
                        m.get(prefix + u, 0)
                        for u in ("fights", "any_direct", *sequence)
                    ]
                    assert seq == sorted(seq, reverse=True)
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


def test_extra_forks_and_fixed_continuation():
    first = report("-first")
    assert first["plan"]["panel"] == TEST and first["plan"]["continuation"] == "split"
    for h, b in report("-branches").items():
        c = b["coverage"]
        assert c["roots"] == 32 and c["branches"] == 2 * c["legal"]
        for obj in (b["values"], b["swaps"]):
            for v in obj.values():
                assert (
                    v["roots"] == 32
                    and v["improved"] + v["worse"] <= v["changed"] <= 32
                )
                assert (
                    v["both_better"] <= v["improved"] and v["both_worse"] <= v["worse"]
                )
        f = first["roles"][h]
        assert f["roots"] == first["plan"]["max_each"] == 16
        assert f["options"] >= 2 * f["roots"]
        assert f["alternative_high"] + f["high_original"] == f["any_high"] <= f["roots"]
        for out in ["wins", "high", "transfer"]:
            assert (
                f[out + "_better"] - f[out + "_worse"]
                == f[out + "_original"] - f[out + "_swapped"]
            )


def test_joint_scale_and_new_streams():
    data = report("-gain")
    probe = report("-probe")
    for k in ["joy", "split", "deep"]:
        key = "joy-off" if k == "joy" else k + "-" + k + "off"
        for hero, series in data[k].items():
            assert set(series) == {"0.0", "0.5", "1.0", "1.5", "2.0"}
            assert (
                series["0.0"]["menu"]["vs_off"] == series["1.0"]["menu"]["vs_one"] == 0
            )
            assert series["1.0"]["context"] == pytest.approx(
                probe[hero]["context"][k]["gap"], abs=2e-5
            )
            assert (
                series["1.0"]["menu"]["vs_off"] == probe[hero]["moves"][key]["changed"]
            )
            for state in series.values():
                assert (
                    state["menu"]["restored"]
                    <= state["menu"]["vs_one"]
                    <= state["menu"]["n"]
                )
                if k == "deep":
                    assert "replay" not in state
                    continue
                v = state["replay"]
                assert v["roots"] == 32 and v["improved"] + v["worse"] <= v["changed"]
            if k != "deep":
                assert series["1.0"]["replay"]["changed"] == 0


def test_extra_frozen_deployment_groups():
    from g11_weight import ACTOR, SCALES

    a, b = report(), report("-weight")
    assert b["multipliers"] == SCALES and b["panel"] == TEST and b["actor"] == ACTOR
    assert b["columns"] == a["paired_columns"]
    for role in ("Ironclad", "Silent"):
        for key in ("deep", "wdeep"):
            for col in ["wins", "high", "runs", "caps", "picks", "skip", "local"]:
                assert a["cells"][key][role][col] == b["cells"][key][role][col]
        for key in SCALES:
            cell = b["cells"][key][role]
            assert cell["runs"] == len(TEST) and cell["caps"] == 0
            assert 0 <= cell["high"] <= cell["wins"] <= cell["runs"]
            if key == "dark":
                assert cell["local"].get("changed", 0) == 0
        for name, items in b["paired"].items():
            k1, k2 = name.split("-")

            def delta(f, k1=k1, k2=k2, role=role):
                return b["cells"][k1][role][f] - b["cells"][k2][role][f]

            if k2 != "wdeep":
                assert abs(delta("high")) <= items[role]["divergent_runs"] <= len(TEST)
            for i, metric in [(0, "wins"), (2, "high")]:
                assert items[role]["delta"][i][0] == pytest.approx(
                    delta(metric) / len(TEST)
                )
