"""Direction, scale and sample pairing checks independent of stored game outputs."""

from collections import Counter

import pytest

import g145_play as play
from g145_mix import compare, coupled, probabilities
from g145_report import contrasts


def test_factorial():
    f = contrasts(play.DESIGN)
    assert all(sum(v) == 0 for v in f.values())
    y = [0.125 + float(a) + 2 * b + 3 * a * b for a, b in play.DESIGN.values()]
    est = {key: sum(p * q for p, q in zip(v, y, strict=True)) for key, v in f.items()}
    assert est["fit_mean"] == 3.25
    assert est["fit_1.0"] == 4
    assert est["interaction_0.5"] == -1.5
    assert est["search_1.5_vs_full"] == 1.75
    with pytest.raises(ValueError):
        contrasts({"parent": (False, 1.0)})


def test_doses():
    for k, (trained, scale) in play.DESIGN.items():
        assert play.multiplier(k) == (scale, 0.25 * scale)
        ref = "joint" if trained else "parent"
        assert play.folder(play.ARMS[k]) == play.folder(play.ARMS[ref])
        assert play.material(k) == play.material(ref)
    assert len(set(play.CODES.values())) == 4


def test_uniform_overlap():
    assert coupled([0.2, 0.8], [0.2, 0.8]) == pytest.approx(0)
    assert coupled([0.7, 0.3], [0.2, 0.8]) == pytest.approx(0.5)
    assert coupled([0, 1, 0], [0, 0, 1]) == pytest.approx(1)
    assert probabilities([1000, 1000]) == pytest.approx([0.5, 0.5])
    with pytest.raises(ValueError):
        coupled([0.1, 0.2], [1.0, 0.0])


def test_offer_pairing():
    def run(i, j):
        return {
            "hero": "A",
            "opening": 1,
            "picks": [[1, 1, [(17, 1), (18, 0)], i, j]],
            "context57": [[j, [2, 0]]],
        }

    x = compare([run(0, 1)], [run(1, 8)], {1: ["card", "C_CARD"]}, {"C"})
    assert x["all"]["changed_at_other_step"] == 1
    assert x["all"]["same_top"] == 1
    assert x["cards"]["C"]["new_shared_picks"] == 1
    assert x["cards"]["C"]["new_expected"] == x["cards"]["C"]["old_expected"]


def test_no_logit_offset_in_direct_fit(monkeypatch):
    torch = pytest.importorskip("torch")
    import g145_train as fit

    def score(net, link, x, pad, pos, kind, edge, combat):
        assert combat
        return (net + edge[..., 0]) / 0.3

    monkeypatch.setattr(fit, "predict", score)

    def gradient(offset):
        net = torch.tensor([0.3, -0.4], requires_grad=True)
        case = (
            torch.zeros(3, 2),
            torch.tensor([1, 2]),
            torch.tensor([1, 1]),
            offset[:, None],
            (torch.tensor([0.5, -0.1]) + offset) / 0.3,
        )
        stats = Counter()
        fit.objective(
            net,
            None,
            [
                {
                    "case": case,
                    "role": "combat",
                    "targets": {"wide": torch.tensor([0.1, 0.9])},
                }
            ],
            "joint",
            stats,
        )
        return net.grad

    base = gradient(torch.zeros(2))
    assert base[0] > 0 and base[1] < 0
    torch.testing.assert_close(base, gradient(torch.tensor([-4.0, 0.0])))


def test_gradient_projection():
    torch = pytest.importorskip("torch")
    from g145_pressure import alignment

    d = alignment(
        {
            "supported": torch.tensor([2.0, 0.0]),
            "other": torch.tensor([-1.0, 1.0]),
            "zero": torch.zeros(2),
        }
    )
    assert d["other"]["relative"] == pytest.approx(-0.5)
    assert d["zero"]["cos"] is None


def test_repair_schedule():
    from g145_coverage import allocate

    data = [
        {"role": "combat", "hero": "A", "family": "play", "tag": t}
        for t in (1, 1, 2, 3, 3)
    ]
    data.append({"role": "draft", "hero": "A", "family": "draft", "tag": 1})
    schedule = [{"combat": [0, 0, 0, 3, 3], "draft": [5]}]
    repaired = allocate(data, schedule)
    assert schedule[0]["combat"] == [0, 0, 0, 3, 3]
    assert repaired[0]["draft"] == [5]
    assert repaired[0]["combat"] in ([0, 1, 2, 3, 4], [0, 2, 1, 3, 4])
    assert repaired == allocate(data, schedule)
    with pytest.raises(ValueError, match="insufficient"):
        allocate(data, [{"combat": [0, 0, 3, 3], "draft": [5, 5]}])
    with pytest.raises(ValueError, match="bad index"):
        allocate(data, [{"combat": [5]}])


def test_repair_nearest_act():
    from g145_coverage import allocate

    rows = [
        {"role": "combat", "hero": "B", "family": "play", "tag": t} for t in (1, 2, 3)
    ]
    assert allocate(rows, [{"combat": [0, 0, 1, 1]}])[0]["combat"] == [0, 0, 1, 2]
    for key in ("hero", "family"):
        with pytest.raises(ValueError, match="insufficient"):
            allocate(
                [*rows[:2], dict(rows[-1], **{key: "Z"})], [{"combat": [0, 0, 1, 1]}]
            )
