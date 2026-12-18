"""Reconcile training, fixed-menu interventions, observed play and paired denominators."""

import json
from pathlib import Path

import pytest

from g12_run import ARMS, PAIRS, SWITCHES, TEST

COMPARISONS = [a + "-" + b for a, b in PAIRS]


def report(suffix=""):
    return json.loads(
        (Path(__file__).with_name("results") / f"graph12{suffix}.json").read_text()
    )


def test_same_parent_real_gradient():
    r = report()
    assert r["plan"]["arms"] == ARMS and r["plan"]["panel"] == TEST
    t = r["train"]
    assert len({v["start"] for v in t.values()}) == 1
    assert len({v["sample"] for v in t.values()}) == 1
    assert len(TEST) == len(set(TEST)) == 128
    assert set(t) == {"joint", "win", "direct", "focus"}
    for name, v in t.items():
        assert v["payment"] == ("W" if name == "win" else "JoyRM16")
        assert v["data"] == t["joint"]["data"] and v["gain"] == 32
        assert v["history"][0]["usage"] == t["joint"]["history"][0]["usage"]
        history = v["history"]
        assert len(history) == 5 and history[0]["max_log_error"] < 0.003
        assert history[0]["usage"]["mixer_only"] == 0
        assert all(step["edge_ppo_grad"] > 0 for step in history[:-1])
        assert all(step["usage"]["menus"] == 1340 for step in history)
        if name != "direct":
            assert all(min(step["mixer_ppo"]) > 0 for step in history[:-1])
            assert all(min(step["mixer_fork"]) > 0 for step in history[:-1])
        else:
            assert not any(step["usage"]["mixer_only"] for step in history)
    coverage = t["joint"]["data"]["coverage"]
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
            assert r["n"] > 0 and max(r["off"], r["full"]) < 0.003
    for k in ("joint", "focus", "off", "double", "reversed", "bypass", "win"):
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
    for x, y in SWITCHES:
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


def test_reserved_streams_and_turn_counts():
    report_b = report("-branches")
    assert len(report_b["files"]) == 64
    assert sum(d["support"]["held_out"] for d in report_b["roles"].values()) == 514
    data = report()["train"]["joint"]["data"]
    for group in ["adaptive", "extra", "files"]:
        assert set(report_b["files"]) == set(data[group])
        assert set(report_b["files"].values()).isdisjoint(data[group].values())
    for d in report_b["roles"].values():
        assert d["support"]["roots"] == 32
        for g in d["policy"].values():
            assert g["roots"] == 32
            assert 0 <= g["correct"] <= g["total"]
            assert g["improved"] + g["worse"] <= g["changed"] <= 32
    for v in report("-use").values():
        for d in v.values():
            assert (
                d.get("one_play", 0) + d.get("multiple_plays", 0)
                == d["repeated_hits"]
                <= d["damaging_turns"]
            )
            assert (
                d.get("redrawn", 0)
                <= d.get("turn_same_original", 0)
                <= d["multiple_plays"]
            )
            assert (
                d.get("auto_no_observed_draw", 0)
                <= d.get("no_observed_draw", 0)
                <= d.get("turn_same_original", 0)
            )


def test_double_weight_keeps_test_panel_and_anchors():
    r = report()
    w = report("-weight")
    assert w["panel"] == TEST and w["multipliers"] == {"double": 2}
    assert w["actor"] == ARMS["joint"]
    for h, x in w["cells"]["double"].items():
        assert x["runs"] == 128 and x["caps"] == 0
        for k in ["joint", "win", "off"]:
            for f in ["wins", "high", "picks", "skip"]:
                assert w["cells"][k][h][f] == r["cells"][k][h][f]
            diff = w["paired"]["double-" + k][h]["delta"]
            assert diff[2][0] == pytest.approx(
                (x["high"] - r["cells"][k][h]["high"]) / 128
            )


def test_single_choice_continuation_and_paired_effects():
    r = report("-first")
    assert set(r) == {"off", "double"}
    for k, v in r.items():
        assert v["plan"]["continuation"] == "joint"
        assert v["plan"]["other"] == k
        assert v["plan"]["panel"] == TEST
        for d in v["roles"].values():
            assert d["options"] >= 2 * d["roots"] and 0 < d["roots"] <= 12
            assert d["alternative_high"] <= d["any_high"] <= d["roots"]
            for side in ("swapped", "original"):
                assert d["high_" + side] <= d["wins_" + side] <= d["roots"]
    for v in report("-probe").values():
        for k, d in v["shifts"].items():
            a, b = k.split("-")
            assert d["increase"] + d["decrease"] <= d["n"]
            assert (
                d["to_positive"] - d["to_nonpositive"]
                == v["context"][a]["gap"]["positive"]
                - v["context"][b]["gap"]["positive"]
            )


def test_effective_dose_on_matched_cards():
    probe = report("-probe")
    for hero, group in report("-dose").items():
        for k, arm in [("1.0", "joint"), ("2.0", "double")]:
            d = group[k]
            assert d["after"] == probe[hero]["moves"][arm + "-off"]["changed"]
            assert d["boosted"] + d["damped"] <= d["supported"]
            assert 0 <= min(d["multiplier"]) <= max(d["multiplier"]) <= 2
            assert d["high_changed"] <= min(d["high"], d["after"])


def test_gain_ablations_and_reserved_scores():
    b = report("-boost")
    checks = report("-boost-probe")
    assert b["plan"] == checks["plan"]
    assert b["plan"]["gain"] == 64 and b["plan"]["panel"] == TEST
    prev = report()
    for k, c in b["plan"]["controls"].items():
        t = b["train"][k]
        ref = prev["train"][c]
        assert t["payment"] == ref["payment"]
        assert (
            t["gain"] == 64 and t["start"] == ref["start"] and t["data"] == ref["data"]
        )
        assert t["history"][0]["usage"] == ref["history"][0]["usage"]
        for h, x in b["cells"][k].items():
            assert x["runs"] == len(TEST) and x["caps"] == 0
            assert x["high"] == b["use"][k][h]["high"]
            assert b["cells"][c][h]["wins"] == prev["cells"][c][h]["wins"]
            m = checks["parity"][k][h]
            assert max(m["full"], m["off"]) < 0.003
            y = checks["branches"][h][k]
            assert 0 <= y["changed"] <= y["roots"] == 32
            assert checks["menus"][h][k]["on"]["n"] == checks["menus"][h][k]["off"]["n"]
            assert b["paired"][k + "-" + c][h][2][0] == pytest.approx(
                (x["high"] - prev["cells"][c][h]["high"]) / 128
            )


def test_divergent_trajectories_reconcile_exactly():
    starts = report("-paths")
    base = report()["cells"]
    base["double"] = report("-weight")["cells"]["double"]
    counts = report("-pairs")
    for h, groups in starts.items():
        for k, group in groups.items():
            a, b = k.split("-")
            for attr in ("paths", "reasons"):
                bins = list(group[attr].values())
                n = sum(v["n"] for v in bins)
                assert 0 < n <= len(TEST)
                if k in counts:
                    assert counts[k][h]["changed"] == n
                for field, key in [("win", "wins"), ("high", "high")]:
                    assert (
                        sum(v[field + "_a"] - v[field + "_b"] for v in bins)
                        == base[a][h][key] - base[b][h][key]
                    )
            assert set(group) == {"paths", "reasons"}
            assert group["paths"].get("skip", {}).get("n", 0) == group["reasons"].get(
                "skip", {}
            ).get("n", 0)
            assert group["paths"].get("take", {}).get("paid_b", 0) == 0
            assert group["paths"].get("skip", {}).get("paid_a", 0) == 0


def test_early_gain_removal_reruns_the_same_policy():
    r = report("-remove")
    comp = report("-boost")
    assert r["lock"]["plan"] == comp["plan"]
    assert r["lock"]["actors"] == comp["train"]["boost"]["actors"]
    for h, v in r["cells"]["boost"].items():
        m = r["cells"]["boff"][h]
        assert v["wins"] == comp["cells"]["boost"][h]["wins"]
        assert m["local"]["changed"] == 0 and m["runs"] == 128 and not m["caps"]
        assert 0 <= r["changed"][h] <= 128
        assert r["paired"][h][2][0] == pytest.approx((v["high"] - m["high"]) / 128)
