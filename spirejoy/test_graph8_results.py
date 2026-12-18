"""Reconcile the public evidence independently of private binaries or videos."""

import json
from pathlib import Path

import pytest

from g8_eval import KEYS

ROOT = Path(__file__).with_name("results")


def report(suffix=""):
    return json.loads((ROOT / f"graph8{suffix}.json").read_text())


def test_paired_denominators():
    result = report()
    assert set(result["cells"]) == set(KEYS)
    for key, cells in result["cells"].items():
        for h, r in cells.items():
            assert r["runs"] == 40 and 0 <= r["high"] <= r["wins"] <= 40
            assert r["caps"] == 0
            assert r["local"]["changed"] <= r["local"]["exposed"]
            if key in ("off", "gate_off", "ramp_off"):
                assert not r["local"]["changed"]
            assert r["follow"].get("with_transfer", 0) <= r["wins"]
            assert set(result["community"][h]) == set(r["picks"])

    def rate(k):
        rows = list(result["cells"][k].values())
        return sum(x["high"] for x in rows) / sum(x["runs"] for x in rows)

    for pair, v in result["paired"]["all"].items():
        a, b = pair.split("-")
        assert v[2][0] == pytest.approx(rate(a) - rate(b))


def test_shared_training_and_gradient():
    t = report()["train"]
    for name, r in t.items():
        assert r["sample"] == t["win8"]["sample"]
        assert r["data"] == t["win8"]["data"]
        assert r["start"] == t["win8"]["start"]
        assert sum(x["branches"] for x in r["data"].values()) == 512
        assert len(r["history"]) == 5
        first = r["history"][0]
        assert first["max_log_error"] < 0.003 and first["ppo_grad"] > 0
        if name in ("ramp8", "gate8"):
            assert first["gate_grad"] > 0
    assert t["gate8"]["history"][0]["usage"] == t["ramp8"]["history"][0]["usage"]


def test_intervention_and_replay():
    probe = report("-probe")
    fork = report("-fork")
    credit = report("-credit")
    assert set(probe["verified"]) == {"gate", "boost", "ramp"}
    for cell in probe["verified"].values():
        assert all(max(x["max_abs"]) < 0.003 for x in cell.values())
    for hero, t in probe["roles"].items():
        for label in ("gate_off", "ramp_off", "off"):
            assert not t[label]["isolated"]["changed"]
        f = fork["results"][hero]
        c = credit[hero]
        assert (
            f["roots"]
            == c["roots"]
            == sum(x.get("n", 0) for x in c["switches"].values())
        )
        assert f["caps"] == 0
        for key, s in zip(("gate_off", "gate"), f["doses"], strict=True):
            assert [
                c["arms"][key][x] for x in ("wins", "high", "reward")
            ] == pytest.approx(s[:3])


def test_all_card_census():
    for h, rows in report("-coverage").items():
        log = report()["train"]["gate8"]["data"][h]
        assert sum(v["sampled"] for v in rows.values()) <= log["menus"]
        assert (
            sum(v["suffixes"] for v in rows.values())
            == log["branches"] - 2 * log["roots"]
        )
        for v in rows.values():
            assert v["sampled"] <= v["taken_or_forked"] <= v["menus"]
            assert v["roots"] <= v["taken_or_forked"] <= v["sampled"] + v["roots"]
