"""Post-hoc paired graph ablations on draft disagreements. Never used as targets."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import g140_bank as bank
import g141_play as play
from g26_eval import encode
from g141_recheck import repeat
from v8_collect import digest

KEYS = ("control", "joint", "bare", "input", "mute", "mismatch", "louder")
PAIRS = (
    ("joint", "bare"),
    ("joint", "input"),
    ("mute", "bare"),
    ("input", "bare"),
    ("joint", "mute"),
    ("louder", "joint"),
    ("joint", "mismatch"),
)


def diffs(stats, options):
    out = {}
    for a, b in PAIRS:
        prefix = a + "-" + b
        out[prefix + "_switch"] = int(options[a] != options[b])
        for f in ("quality", "clear", "passed", "win", "full"):
            out[prefix + "_" + f] = stats[a + "_" + f] - stats[b + "_" + f]
    return out


def main():
    import torch

    import g138_model as model
    import g140_train as fit
    from g134_diagnostics import aggregate
    from g141_diagnostics import predict
    from g141_rank import pairs

    torch.set_num_threads(1)
    models = {k: model.read(play.folder(play.ARMS[k])) for k in play.NAMES}
    rows, _ = fit.load("hold", models["guard"][0])
    subset = []
    for t in rows:
        if t["family"] != "draft":
            continue
        a = int(t["p"].argmax())
        ii, jj = pairs(t["full"]).T
        rivals = ii[jj == a]
        if len(rivals):
            subset.append((t, a, rivals))
    predict(models, [t for t, _, _ in subset])
    jobs = {(j[1], j[2], j[3]): j for j in bank.jobs("hold")}
    tasks = []
    for t, a, rivals in subset:
        opt = {k: int(t["dist"][k].argmax()) for k in KEYS}
        tasks.append(
            (
                jobs[t["hero"], t["opening"], t["tag"]],
                t["index"],
                t["full"],
                opt,
                a,
                rivals,
            )
        )
    ref = Path("results/graph141-recheck.json")
    previous = json.loads(ref.read_text())
    with ProcessPoolExecutor(7) as pool:
        data = list(pool.map(repeat, tasks))
    report = {"actors": {k: play.stamp(k) for k in play.NAMES}, "groups": {}}
    for hero in ("all", "Ironclad", "Silent"):
        joined = [
            (s, n, v, t[3])
            for (h, r, s, n, v), t in zip(data, tasks, strict=True)
            if hero == "all" or hero == h
        ]
        base = previous["groups"][hero + "/draft"]
        values = aggregate([(s, v) for s, n, v, o in joined])
        if (
            len(joined) != base["menus"]
            or sum(n * 8 for s, n, v, o in joined) != base["branches"]
            or any(
                not np.array_equal(values["stats"][k], v)
                for k, v in base["stats"].items()
            )
        ):
            raise ValueError("previous reroll did not reproduce")
        d = aggregate([(s, diffs(v, o)) for s, n, v, o in joined])
        d["changed"] = {
            a + "-" + b: sum(o[a] != o[b] for s, n, v, o in joined) for a, b in PAIRS
        }
        report["groups"][hero] = d
        print(hero, d["changed"], d["stats"]["joint-bare_full"])
    report["source"] = {
        str(p): digest(Path(p))
        for p in [
            ref,
            "g141_graphcheck.py",
            "g141_recheck.py",
            "g141_diagnostics.py",
            "g134_diagnostics.py",
        ]
    }
    Path("results/graph141-graphcheck.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
