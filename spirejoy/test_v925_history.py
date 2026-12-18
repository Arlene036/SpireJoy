from copy import deepcopy

import pytest

from test_v923 import FINISH, FLASH, HIT, SETUP, START, fight
from v925_history import summarize, verify


def earlier(first):
    return dict(fight(SETUP + [START, FLASH, HIT, FINISH]), earlier=[1, 2, first])


def test_earlier_is_off_policy_input_and_excludes_shared_prefix():
    old = {
        "start": 10,
        "end": 20,
        "bosses": {},
        "won": True,
        "fork": [1, 1, 0, 0, 3],
        "picks": [],
    }
    new = dict(old, earlier={"1": earlier(9), "2": earlier(10)})
    verify([old], [new])
    c = summarize([new])
    assert c["branch_earlier_prefix_excluded"] == 1
    assert (
        c["branch_earlier_observed"]
        == c["branch_earlier_verified"]
        == c["branch_earlier_hit_runs"]
        == 1
    )
    assert c["branch_earlier_hit_events"] == 1
    with pytest.raises(ValueError, match="trajectory changed"):
        verify([old], [dict(new, picks=[1])])
    with pytest.raises(ValueError, match="trajectory count"):
        verify([old], [])
    bad = deepcopy(new)
    bad["earlier"]["1"]["earlier"][2] = 20
    with pytest.raises(ValueError, match="fight metadata"):
        verify([old], [bad])


def test_unavailable_evidence_stays_visible():
    f = earlier(1)
    f["events"] = []
    g = {"start": 0, "end": 20, "won": True, "bosses": {}, "earlier": {"1": f}}
    counts = summarize([g, dict(g, won=False)])
    assert counts["natural_runs"] == 2
    assert (
        counts["natural_wins"]
        == counts["natural_earlier_unknown_missing encounter start"]
        == 1
    )
    assert counts["natural_earlier_verified"] == 0
