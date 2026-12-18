"""Reconcile training, fixed-menu interventions, observed play and paired denominators."""

import json
from pathlib import Path

import pytest

from g9_run import ARMS, COMPARISONS, KEYS, TEST


def report(suffix=""):
    return json.loads(
        (Path(__file__).with_name("results") / f"graph9{suffix}.json").read_text()
    )


def test_common_training():
    experiment = report()
    assert experiment["arms"] == ARMS
    t = experiment["train"]
    s = t["ramp8"]
    assert len({v["start"] for v in t.values()}) == 1
    assert len({v["sample"] for k, v in t.items() if k != "ramp8"}) == 1
    coverage = report("-coverage")
    for label, r in t.items():
        assert len(r["history"]) == 5
        first = r["history"][0]
        assert (
            first["max_log_error"] < 0.003
            and first["ppo_grad"] > 0
            and first["gate_grad"] > 0
        )
        assert first["scale"] == 4 and first["usage"]["menus"] == 1340
        if label == "ramp8":
            continue
        assert r["data"] == t["win9"]["data"]
        assert r["increment"] == (3 if label == "strong9" else 1)
        assert r["payment"] == ("W" if label in ("win9", "postwin9") else "JoyRM16")
        for h, v in r["data"]["coverage"].items():
            panel = coverage[h]["coverage"]
            assert v["roots"] == panel["wide"]["menus"] == 4 * s["data"][h]["roots"]
            assert v["branches"] == 2 * v["legal"] == 2 * panel["wide"]["options"]
            assert v["menus"] == panel["all"]["menus"]
            assert (
                panel["sparse"]["identities"]
                < panel["wide"]["identities"]
                <= panel["all"]["identities"]
            )
        if label in ("win9", "wide9"):
            assert r["tail"] is None
        else:
            assert r["tail"] == t["balanced9"]["tail"]
            for v in r["tail"]["coverage"].values():
                assert v["episodes"] == 2 * v["options"] and v["roots"] == 32
                assert v["verified_rows"] >= v["combat"] + v["build"] + v["draft"] > 0
                assert v["binary_changes"] <= v["utility_changes"] <= v["options"]
            assert first["suffix_usage"]["menus"] == sum(
                v["draft"] for v in r["tail"]["coverage"].values()
            )
    assert t["balanced9"]["history"][0]["usage"] == t["strong9"]["history"][0]["usage"]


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


def test_interventions():
    p = report("-probe")
    assert set(p["verified"]) == set(KEYS)
    for row in p["verified"].values():
        assert all(max(v["max_abs"]) < 0.003 for v in row.values())
    by_role = report("-credit")
    assert sum(r["roots"] for r in by_role.values()) == 33
    for h, r in p["roles"].items():
        for k in ("off", "balanced_off", "strong_off"):
            assert not r[k]["isolated"]["changed"]
        for k, v in by_role[h]["arms"].items():
            assert v["better"] + v["worse"] <= v["changed"] <= by_role[h]["roots"]
            assert v["high"] <= v["wins"] <= by_role[h]["roots"]


def test_query_effect_by_margin():
    from g9_gap import PAIRS

    probe = report("-probe")
    for h, t in report("-gaps").items():
        for key, base in PAIRS.items():
            m = probe["roles"][h][key][base]
            for k in ("n", "changed"):
                assert m[k] == sum(v[k] for v in t[key]["groups"].values())
            assert m["between"] == sum(v["swap"] for v in t[key]["groups"].values())
