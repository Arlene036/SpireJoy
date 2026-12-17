"""Invariants for the independent fork sampler, ranking and post-training audit."""

import gzip
import json
from copy import deepcopy

import numpy as np
import pytest

from v8_collect import PANELS
from v8_fork import REPS, ROLES, STARTS, TEST, extract_screens, schedule
from v8_fork_data import coverage, parse, practice_episodes, strict_pairs


def example():
    root = {
        "cb": 7,
        "logits": [12.0, -2.0],
        "cls_tok": [0, 1],
        "cls_kind": [17, 18],
        "is_combat": False,
        "dtype": 10,
        "a": 0,
    }
    lines = [{"root": root, "act": 2, "ordinal": 1, "offers": [555, 0], "floor": 20}]
    for rep in range(REPS):
        for a in range(2):
            if rep == 0:
                lines.append({"cb": 8, "is_combat": True})
            lines.append(
                {
                    "branch": a,
                    "rep": rep,
                    "practice": rep == 0,
                    "end": {"counts": [0, 1], "outcome": "won" if a == 1 else "lost"},
                }
            )
    return lines + [
        {
            "done": True,
            "start": 45,
            "outcome": "lost",
            "role": "Silent",
            "visits": [2, 2, 0],
            "offsets": [2, 1, 3],
        }
    ]


def parse_example(rows):
    return parse(rows, "Silent", 45, 2)


def test_disjoint_starts_and_practice():
    assert set(STARTS).isdisjoint(TEST)
    for block in PANELS.values():
        assert set(STARTS).isdisjoint(block) and set(TEST).isdisjoint(block)
    for s in STARTS:
        entries = [row for row in schedule() if row[1] == s]
        assert {r[0] for r in entries} == set(ROLES)
        assert len({r[2] for r in entries}) == 1
    for role in ROLES:
        assert [
            p for r, _, part, p in schedule() if r == role and p and part == "train"
        ] == [1, 2, 3]
        assert not any(p for r, _, part, p in schedule() if part == "validation")


def test_skip_and_rare_actions_fully_covered_no_forced_ppo():
    data = parse_example(example())
    c = coverage(data)["Silent"]
    assert c["low_mass_won_twice"] == 1 and c["menus_with_skip"] == 1
    assert c["attempted"] == c["legal"] == 2 and c["continuations"] == 4
    assert c["strict_pairs"] == c["alt_won_both_parent_lost_both"] == 1
    assert strict_pairs(data[0]["outcomes"]) == [(1, 0)]
    episodes = list(practice_episodes(data))
    assert [p[0][0]["cb"] for p in episodes] == [8, 8]
    assert [p[-1] for p in episodes] == [0, 1]
    renamed = example()
    renamed[0]["offers"][0] = 999
    assert coverage(parse_example(renamed)) == coverage(data)


@pytest.mark.parametrize(
    "broken",
    [
        "missing",
        "duplicate",
        "forced",
        "offset",
        "budget",
        "aborted",
        "extra",
        "missing_kind",
    ],
)
def test_reject_incomplete_or_leaking_menu(broken):
    x = deepcopy(example())
    if broken == "missing":
        x.pop(-2)
    elif broken == "duplicate":
        x.insert(-1, x[-2])
    elif broken == "forced":
        x[1]["cb"] = 7
    elif broken == "offset":
        x[-1]["offsets"][1] = 0
    elif broken == "budget":
        x[-2]["practice"] = True
    elif broken == "aborted":
        x[-2]["end"]["outcome"] = "timeout"
    elif broken == "extra":
        x.append(x[-1])
    else:
        x[0]["root"]["cls_kind"].pop()
    with pytest.raises(ValueError):
        parse_example(x)


def test_rank_ignores_ties_and_disagreements():
    assert not strict_pairs(np.array([[1, 0], [0, 1]]))
    assert not strict_pairs(np.array([[1, 1], [1, 1]]))
    y = np.array([[1, 0, 1], [1, 0, 0]])
    assert strict_pairs(y) == [(0, 1)]
    assert strict_pairs(y[:, ::-1]) == [(2, 1)]


def test_rank_direction_and_permutation():
    torch = pytest.importorskip("torch")
    from v8_fork_train import rank_loss

    z = torch.tensor([-2.0, 3.0, 5.0], requires_grad=True)
    term = rank_loss(z, [(0, 1)])
    assert torch.equal(term, rank_loss(z.flip(0), [(2, 1)]))
    term.backward()
    assert z.grad[0] < 0 < z.grad[1] and z.grad[2] == 0
    assert rank_loss(z, []).item() == 0


def test_dump_matches_actual_pick_and_counts_shop(tmp_path):
    screen = {"dtype": 10, "floor": 5, "cls_kind": [17, 18]}
    shop = {"dtype": 14, "floor": 8, "cls_kind": [27, 22]}
    file = tmp_path / "input"
    dest = tmp_path / "saved.gz"
    file.write_text(
        "".join(
            json.dumps(d, separators=(",", ":")) + "\n"
            for d in [screen, {"pick": 1}, shop, {"pick": 0}, shop, {"pick": 1}]
        )
    )
    args = {"picks": [[5, [[17, 8], [18, 0]], 1]]}
    stats = extract_screens(file, dest, args)
    assert stats == {"shop_decisions": 2, "shop_floors": 1, "removals": 1}
    with gzip.open(dest) as f:
        assert json.load(f) == screen
    args["picks"][0][2] = 0
    with pytest.raises(ValueError):
        extract_screens(file, dest, args)


@pytest.mark.parametrize("delta,expected", [(0.0, 0.0), (0.2, 0.2), (8.0, 1.0)])
def test_cap_rank_gradient_preserves_ppo_component(delta, expected):
    torch = pytest.importorskip("torch")
    from v8_fork_train import match_norm

    m = torch.nn.Linear(2, 1, bias=False)
    original = torch.tensor([[1.0, 0.0]])
    m.weight.grad = torch.tensor([[1.0, delta]])
    result = match_norm(m, {"weight": original})
    assert torch.allclose(m.weight.grad, torch.tensor([[1.0, expected]]))
    assert 0 < result["scale"] <= 1
    assert torch.equal(original, torch.tensor([[1.0, 0.0]]))


def test_expected_coverage_is_per_menu_and_handles_unreached_slots():
    from v8_fork_audit import expected_distinct

    # ID 5 appears in one of two slots, then another independent one of two.
    assert expected_distinct([[[5, 5], []], [[5], []]]) == 0.75
    assert expected_distinct([[[1, 2], [1, 3]], [], [[]]]) == 2


def test_late_selection_is_by_position_only():
    from v8_late import offsets

    visits = [8, 4, 6]
    assert offsets([0, 5, 4], "Silent", 101) == [0, 5, 4]
    assert offsets([0, 6, 4], "Ironclad", 102) == [0, 5, 4]
    observed = set()
    for s in range(100):
        at = offsets(visits, "Silent", s)
        assert at == offsets(visits, "Silent", s)
        slots = [
            (i, j) for i, (n, j) in enumerate(zip(visits, at, strict=True)) if j < n
        ]
        assert len(slots) == 1
        observed.update(slots)
    assert observed == {(0, 5), (0, 6), (0, 7), (2, 5)}


def test_published_panels_have_the_right_denominators():
    from pathlib import Path

    loc = Path("results/v8-fork.json")
    if not loc.exists():
        pytest.skip("requires completed evaluation")
    data = json.loads(loc.read_text())
    if "extended" not in data:
        pytest.skip("requires the late coverage panel")
    audit = json.loads(Path("results/v8-fork-coverage.json").read_text())
    for role in ROLES:
        assert sum(data["reached"][role].values()) == audit[role]["visited"]["menus"]
        for split in ("train", "validation"):
            before = data[split]["coverage"][role]
            added = data["late_" + split]["coverage"][role]
            combined = data["combined_" + split][role]
            for key in ("legal", "attempted", "menus", "strict_pairs", "continuations"):
                assert combined[key] == before[key] + added[key]
            assert combined["attempted"] == combined["legal"]
            assert combined["continuations"] == REPS * combined["legal"]
            assert not added["practice_branches"]
        out = data[role]
        for k in data["weights"]:
            assert out[k]["runs"] == len(TEST)
            assert 0 <= out[k]["highlights"] <= out[k]["wins"] <= out[k]["runs"]
            assert out[k]["human_joy"] is out[k]["human_transfer"] is None
            if k != "fork":
                record = out["paired"][k]["victory"]
                assert (
                    record["gained"] - record["lost"]
                    == out["fork"]["wins"] - out[k]["wins"]
                )
        counts = out["replay"]["counts"]
        assert counts["mismatches"] == 0 and counts["menus"] >= out["fork"]["menus"]
        assert counts["parent_changed"] == sum(
            b["count"] for b in out["replay"]["vs_parent_switches"]
        )


def test_winning_a_run_does_not_imply_the_card_was_used():
    pytest.importorskip("torch")
    from v8_fork_eval import credit_audit

    m = parse_example(example())[0]
    m["outcomes"] = 1 - m["outcomes"]
    for outcome in m["grid"].values():
        outcome["end"]["plays"] = {"OTHER": 5}
    vocab = {555: ("card", "X_CARD")}
    assert credit_audit([m], vocab)["Silent"]["never_actively_played"] == 1
    for rep in range(REPS):
        m["grid"][rep, 0]["end"]["plays"]["X"] = 1
    assert credit_audit([m], vocab)["Silent"]["actively_played_in_both"] == 1
