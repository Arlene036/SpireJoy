from copy import deepcopy

from v921_effects import audit


def test_power_visibility_probe_keeps_the_source_log_and_does_not_assign_credit():
    records = [
        (0, 0, 0, ["begin"]),
        (3, 1, 0, ["draw", 1, "a", True]),
        (3, 1, 0, ["play", 1, "a", False, 0]),
        (3, 0, 0, ["power", "generic", 2, True]),
        (3, 1, 0, ["finish", 1, "a"]),
        (4, 0, 0, ["flash", "generic"]),
        (9, 0, 0, ["power", "other", 5, False]),
    ]
    boss = {"boss": "test", "events": list(enumerate(records))}
    original = deepcopy(boss)
    stats = audit(boss)
    assert stats["nonzero_status_events"] == 2
    assert stats["outside_play"] == stats["after_turn8"] == 1
    assert stats["with_later_flash"] == 1
    assert stats["eight_raw_changed"] == stats["full_raw_changed"] == 0
    assert boss == original
