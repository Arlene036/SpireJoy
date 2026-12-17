"""Ensure causal conditioning, valid grouping and no policy or preference fields."""

import json

import pytest

torch = pytest.importorskip("torch")
fp = pytest.importorskip("firejoy_pretrain")


def test_no_sibling_leakage():
    parts = fp.partition(list(range(160)))
    assert [len(v) for v in parts.values()] == [96, 32, 32]
    assert sorted(i for group in parts.values() for i in group) == list(range(160))
    with pytest.raises(ValueError):
        fp.partition([5] * 160)


def test_only_calibration_split(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(["eval", "a", "b", "c", list(range(160))])
    )
    with pytest.raises(ValueError, match="calibration"):
        fp.load_data(tmp_path)


def test_anonymous_effects_and_terminal_round():
    events = [
        (0, ["begin"]),
        (1, ["draw", 13, "x", False]),
        (1, ["discard", 13, "x"]),
        (1, ["play", 13, "x", True]),
        (1, ["gain", 2]),
        (1, ["finish", 13]),
        (2, ["play", 13, "x", False]),
        (2, ["hit", 11, 7, -8, True]),
        (2, ["finish", 13]),
    ]

    def encode(hp, name):
        return fp.summarize_fight(
            {
                "events": [
                    [i, [t, 2, 0, [name if f == "x" else f for f in row]]]
                    for i, (t, row) in enumerate(events)
                ],
                "turns": 1,
                "hp": hp,
            }
        )

    x = encode(1, "a")
    torch.testing.assert_close(x, encode(77, "b"))
    assert x.shape == (2, fp.N)
    assert x[0, fp.FIELDS.index("discard_auto")] == 1
    assert x[1, fp.FIELDS.index("repeated_instance")] == 1
    assert x[1, fp.FIELDS.index("damage")] == 7


def test_targets_and_padding():
    a = torch.arange(4.0)[:, None].repeat(1, fp.N)
    x, y, mask = fp.batch([("x", a), ("y", a[:2])])
    assert mask.tolist() == [[True, True, True], [True, False, False]]
    torch.testing.assert_close(x[mask] + 1, y)


@torch.no_grad()
def test_future_and_padding_do_not_change_prefix(tmp_path):
    model = fp.Encoder(torch.zeros(fp.N), torch.ones(fp.N)).eval()
    x = torch.rand(2, 6, fp.N)
    expected = model(x)[:, :3]
    x[:, 3:] = 100
    torch.testing.assert_close(model(x)[:, :3], expected)
    torch.testing.assert_close(model(x[:, :3]), expected)
    path = tmp_path / "model.pt"
    torch.save(
        {"task": "next_turn", "fields": fp.FIELDS, "model": model.state_dict()}, path
    )
    torch.testing.assert_close(fp.restore(path)(x)[:, :3], expected)
