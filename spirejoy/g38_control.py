"""Extra audit. Match the strict training openings and demonstrate a zero update only if every W is zero."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import g36_design as early
import g37_design as middle
import g38_design as last
from g26_eval import HEROES, identity
from g34_rollout import collect as draw_early
from g35_strict import MODELS, validate
from g37_rollout import collect as draw_middle
from g38_report import save
from g38_rollout import collect


def verify(item):
    stage, path, hero, opening, stream = item
    args = (
        MODELS["random"],
        hero,
        opening,
        stream,
        path / f"{hero}-{opening}-{stream}.bin",
        stream == 1,
    )
    if stage == "early":
        episode = draw_early(*args, False, full=True)
    elif stage == "middle":
        episode = draw_middle(*args)
    else:
        episode = collect(*args, 1.0)
    g, rows, _, extra = episode
    trials = [a for r in rows for t in r.get("trials", []) for a in t]
    if g["won"] or g["cap"] or any(a["won"] for a in trials):
        raise ValueError("zero-update shortcut invalid")
    return Counter(
        natural=1,
        acts=g["acts"],
        draws=len(trials),
        withheld=extra.get("withheld_branches", 0),
    )


def main(workers):
    root = identity(MODELS["random"])
    initial = validate("victory")["blocks"][0]
    if (
        root != identity(MODELS["victory"])
        or initial["steps"]
        or initial["branch_wins"]
        or any(c["won"] for c in initial["outcomes"].values())
    ):
        raise ValueError("nonzero initial signal")
    stats = {"train_start": root, "first": initial}
    with TemporaryDirectory(dir=last.OUT) as tmp, ThreadPoolExecutor(workers) as pool:
        for stage, protocol, n in (
            ("early", early, 8),
            ("middle", middle, 4),
            ("last", last, 4),
        ):
            jobs = (
                (stage, Path(tmp), h, protocol.BASE + i, s)
                for i in range(protocol.STEPS * n)
                for h in HEROES
                for s in (1, 2)
            )
            c = Counter()
            for row in pool.map(verify, jobs):
                c.update(row)
            print(stage, c, flush=True)
            stats[stage] = dict(c)
    if root != identity(MODELS["random"]):
        raise ValueError("changed root")
    save("-control", stats)


if __name__ == "__main__":
    main(int(sys.argv[1]))
