"""Read-only equality test for the first optimizer step after routing."""

import json
from collections import Counter

import torch

from v9_run import done
from v914_run import OUT as FULL
from v919_run import OUT as ZERO
from v919_run import compare as compare_zero
from v920_run import OUT, compare


def check():
    folders = [p / "epoch1" for p in (FULL, ZERO, OUT)]
    if not all(done(p) for p in folders):
        raise ValueError("missing first update")
    full, zero, trial = [json.loads((p / "summary.json").read_text()) for p in folders]
    compare(full, trial)
    compare_zero(full, zero)
    for row in (full, zero, trial):
        if (
            row["epoch"] != 1
            or row["parent"] != full["parent"]
            or row["gradient"]["pre_clip"] >= 0.5
        ):
            raise ValueError("expected the same parent and no global clipping")
    a, b, c = [
        torch.load(p / "joint.pt", weights_only=True, map_location="cpu")["model"]
        for p in folders
    ]
    if a.keys() != b.keys() or a.keys() != c.keys():
        raise ValueError("different model schemas")
    stats = Counter()
    for k, v in c.items():
        private = k.startswith(("build_norm.", "build_last.", "base.head_ooc."))
        target, other = (a, b) if private else (b, a)
        name = "private_build" if private else "other"
        if not torch.equal(target[k], v):
            raise ValueError(f"unexpected update to {k}")
        stats[name + "_matched"] += 1
        stats[name + "_different_from_opposite_arm"] += int(
            not torch.equal(other[k], v)
        )
    g = trial["gradient"]
    if stats["private_build_matched"] != g["retained_tensors"]:
        raise ValueError("wrong number of private tensors")
    return {
        **stats,
        "blocked_squared_norm_fraction": (g["blocked_rank_norm"] / g["fork_norm"]) ** 2,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = check()
    (OUT / "route.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)
