"""Checks for the boundary between preference research and actor training."""

import hashlib

import pytest

from firejoy_preferences import ROOT, load, render, validate, verify_description


@pytest.fixture
def corpus():
    v, r, c = load()
    return list(v.values()), r, c


def test_checked_in_review_is_current():
    v, r, c = load()
    assert (ROOT / "INDEX.md").read_text(encoding="utf8") == render(v, r, c)
    assert {i["character"] for i in r if i["judgment"] == "preferred"} == {
        "Silent",
        "Ironclad",
    }
    assert all(
        (i["judgment"] == "exclude" or v[i["source"]]["provenance"] == "player_account")
        for i in r
    )
    assert all(i["scope"] != "run" for i in r if i["judgment"] == "preferred")


@pytest.mark.parametrize(
    "kind",
    ["ai_run", "viewer", "comments", "danmaku", "title", "action", "review_only"],
)
def test_only_player_accounts_can_supply_experience(corpus, kind):
    v, r, c = corpus
    src = next(i for i in v if i["source"] == r[0]["source"])
    src["provenance"] = kind
    with pytest.raises(ValueError, match="provenance|player account"):
        validate(v, r, c)


@pytest.mark.parametrize(
    "locator", ["danmaku", "title", "comments", "choice", "L0", "L9-1", "asr:1-2"]
)
def test_invalid_locations_rejected(corpus, locator):
    v, r, c = corpus
    r[0]["location"] = locator
    with pytest.raises(ValueError):
        validate(v, r, c)


def test_no_implicit_direction_or_missing_reference(corpus):
    v, r, c = corpus
    row = next(i for i in r if i["judgment"] == "preferred")
    row["alternative"] = ""
    with pytest.raises(ValueError, match="comparison"):
        validate(v, r, c)
    row["alternative"] = row["subject"]
    with pytest.raises(ValueError, match="comparison"):
        validate(v, r, c)
    row["judgment"] = "positive"
    with pytest.raises(ValueError, match="comparison"):
        validate(v, r, c)


def test_a_frame_alone_cannot_be_promoted(corpus):
    v, r, c = corpus
    row = next(
        i
        for i in r
        if i["location"].startswith("frame:") and i["character"] == "Silent"
    )
    src = next(i for i in v if i["source"] == row["source"])
    src["provenance"] = "player_account"
    row.update(scope="mechanism", judgment="positive")
    with pytest.raises(ValueError, match="frame"):
        validate(v, r, c)


def test_disallow_out_of_bounds_or_duplicate_evidence(corpus):
    v, r, c = corpus
    for a, b, d in [(v + v[:1], r, c), (v, r + r[:1], c), (v, r, c + c[:1])]:
        with pytest.raises(ValueError):
            validate(a, b, d)
    c[0]["second"] = next(i["seconds"] for i in v if i["source"] == c[0]["source"])
    with pytest.raises(ValueError, match="timestamp"):
        validate(v, r, c)


def test_digest_and_line_ranges():
    key = "BV0000000000"
    data = {"bv": key, "duration": 3, "author": "test", "desc": "first\n\nlast"}
    video = {
        "source": key,
        "channel": "test",
        "seconds": "3",
        "description_sha256": hashlib.sha256(data["desc"].encode()).hexdigest(),
    }
    verify_description(video, data, [{"source": key, "location": "L3"}])
    for span in ["L2", "L3-4"]:
        with pytest.raises(ValueError, match="evidence lines"):
            verify_description(video, data, [{"source": key, "location": span}])
    with pytest.raises(ValueError, match="description changed"):
        verify_description(video, dict(data, desc="edited"), [])


def test_reject_extra_training_columns(tmp_path):
    (tmp_path / "sources.csv").write_text(
        (ROOT / "sources.csv")
        .read_text()
        .replace("channel,", "channel,picked_card,", 1)
    )
    with pytest.raises(ValueError, match="unexpected columns"):
        load(tmp_path)


def test_player_reports_are_physically_separate(tmp_path):
    for name in ["sources.csv", "experiences.csv", "exclusions.csv", "checks.csv"]:
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    p = tmp_path / "experiences.csv"
    with p.open("a", encoding="utf8") as f:
        f.write(
            (ROOT / "exclusions.csv").read_text(encoding="utf8").splitlines()[1] + "\n"
        )
    with pytest.raises(ValueError, match="misfiled"):
        load(tmp_path)
