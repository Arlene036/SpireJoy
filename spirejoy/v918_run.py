"""V9.14 joint training with fresh simulation support for fork labels only."""

import fcntl
import json

from v914_run import check_matched
from v915_run import run
from v916_gaps import audit
from v918_collect import OUT, gather


def compare(before, after):
    if before.get("confirmation_sha256") or any(
        x.get("relative_rank")
        or x.get("reward_spread")
        or not x.get("fixed_bias")
        or not x.get("fix_spread")
        or not x.get("tail")
        or x.get("build_block_lr_multiplier", 1.0) != 1
        for x in (before, after)
    ):
        raise ValueError("wrong confirmation treatment")
    check_matched(before, after)
    report = json.loads((OUT / "confirmation.json").read_text())
    batch = report["batches"][after["batch"]]
    if after.get("confirmation_sha256") != report["mask_sha256"] or any(
        after["ranking"][name] != sum(role.get(metric, 0) for role in batch.values())
        for name, metric in (
            ("confirmed_pairs", "confirmed"),
            ("confirmed_menus", "retained_menus"),
            ("pairs", "pairs"),
        )
    ):
        raise ValueError("ranking confirmation mismatch")


if __name__ == "__main__":
    if not (OUT / "collected.json").is_file():
        gather()
    run(OUT, "V9.18", compare, confirmed_only=True)
    target = OUT / "gaps.json"
    with (OUT / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not target.is_file():
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(audit(OUT), indent=2, allow_nan=False) + "\n")
            tmp.replace(target)
