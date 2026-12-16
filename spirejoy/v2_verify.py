"""Verify frozen model and paired records independently, including shared wins."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from v2_env import ROLES, ROOT, TEST, load


def verify():
    from v3_data import DEV as dev3
    from v3_data import TEST as test3

    locked = (ROOT / "selection.txt").read_text().splitlines()[1:]
    for line in locked:
        digest, path = line.split()
        assert sha256(Path(path).read_bytes()).hexdigest() == digest, path
    stamp = sha256((ROOT / "blend.pt").read_bytes()).hexdigest()
    report = json.loads((ROOT / "test-blend.json").read_text())
    assert len(set(TEST)) == len(TEST) == 1000
    checks = {}
    for c in ROLES:
        decks = {}
        changes = {act: Counter() for act in (1, 2, 3)}
        for arm, folder in (("base", "test_base"), ("model", "test_blend")):
            root = ROOT / folder
            extra = (
                {root / f"{c}-{s}.gz" for s in (*dev3, *test3)}
                if arm == "model"
                else set()
            )
            assert set(root.glob(f"{c}-*.gz")) - extra == {
                root / f"{c}-{s}.gz" for s in TEST
            }
            won = {}
            picks = 0
            for s in TEST:
                d = load(root / f"{c}-{s}.gz")
                assert (d["role"], d["seed"], d["soft"]) == (c, s, False)
                assert d["outcome"] in ("won", "lost")
                if arm == "base":
                    assert all(p["selected"] == p["teacher"] for p in d["path"])
                else:
                    assert d["hash"] == stamp
                    # Compare the two policies on identical screens visited by V2.
                    for p in d["path"]:
                        if p["type"] != 10:
                            continue
                        orig, new = p["teacher"], p["selected"]
                        if orig == new:
                            change = "same"
                        elif p["kinds"][new] == 18:
                            change = "now_skip"
                        elif p["kinds"][orig] == 18:
                            change = "now_pick"
                        elif p["kinds"][orig] == p["kinds"][new] == 17:
                            change = "different_card"
                        else:
                            change = "other"
                        changes[p["act"]][change] += 1
                if d["outcome"] == "won":
                    won[s] = len(d["deck"])
                picks += sum(p["type"] == 10 for p in d["path"])
            row = report[c][arm]
            assert row["n"] == 1000 and len(won) == row["wins"]
            assert sum(won.values()) / len(won) == row["win_size"]
            assert picks == row["picks"]
            decks[arm] = won
        a, b = decks["base"], decks["model"]
        common = a.keys() & b.keys()
        assert len(a) - len(common) == report[c]["lost_wins"]
        assert len(b) - len(common) == report[c]["new_wins"]
        assert (
            sum(sum(x.values()) for x in changes.values())
            == report[c]["model"]["picks"]
        )
        checks[c] = {
            "same_screen_on_v2_path": changes,
            "both_won": len(common),
            "smaller": sum(b[s] < a[s] for s in common),
            "same_size": sum(b[s] == a[s] for s in common),
            "larger": sum(b[s] > a[s] for s in common),
            "mean_size_change": sum(b[s] - a[s] for s in common) / len(common),
        }
    print(checks)
    (ROOT / "shared-wins.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    verify()
