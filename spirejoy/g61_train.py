"""Paired joint PPO continuation. Each update rechecks every sampled logit."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch

from g26_eval import HEROES, encode
from g26_train import checkpoint
from g56_policy import SEED
from g57_policy import shaped
from g60_pilot import TEMP
from g60_policy import path as incoming
from g60_ppo import update
from g60_rows import collect, policy
from g61_aux import Auxiliary
from g61_policy import BASE, END, FIRST, START, hashes, parent, path, prior
from joyrm.combat60 import History
from v8_collect import digest


def run(arm, n, smoke=False):
    base = parent(arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = hashes()
    initial_actor = prior(base)
    root = BASE / ("smoke" if smoke else arm)
    root.mkdir(parents=True, exist_ok=smoke)
    mode, weight = ("unit", 0.0) if arm == "victory" else ("all", 0.25)
    baseline = History()
    actor = policy(mode)
    actor.load_state_dict(
        torch.load(incoming(base, FIRST) / "scratch.pt", weights_only=True)
    )
    weights = {str(FIRST): checkpoint(actor, root / f"step{FIRST}")}
    if weights[str(FIRST)] != initial_actor["weights"][str(FIRST)]:
        raise ValueError("wrong initialization")
    aux = Auxiliary(actor, arm) if arm in ("value", "flat") else None
    params = [x for x in actor.parameters() if x.requires_grad]
    opt = torch.optim.Adam(params, lr=0.00065, eps=1e-6)
    with ThreadPoolExecutor(n) as pool, (root / "train.jsonl").open("w") as log:
        for i in range(FIRST, FIRST + 2 if smoke else END):
            folder = root / "current"
            start = (162690000 if smoke else START) - 8 * FIRST
            initial = actor.export(folder)
            tasks = [
                (
                    folder,
                    h,
                    start + 8 * i + j,
                    stream,
                    mode,
                    {0: "10", 2: "1,2"}.get(j % 4) if stream == 1 else None,
                )
                for j in range(8)
                for h in HEROES
                for stream in (1, 2)
            ]
            data = list(pool.map(collect, tasks))
            used = shaped(data, 1.0) if base == "joint" else data
            stage = "win" if arm == "victory" else "joint"
            stats = update(actor, opt, used, stage, baseline, weight)
            stats["auxiliary"] = aux.step() if aux else []
            baseline.observe(data)
            extra = Counter()
            for r, rows in data:
                for row in rows:
                    if "branches" in row:
                        label = "combat" if row["is_combat"] else "draft"
                        extra[label] += 1
                        extra[label + "_actions"] += len(row["branches"])
                        extra["branch_wins"] += sum(x["won"] for x in row["branches"])
            cells = {
                h: {
                    k: sum(x[k] for x, _ in data if x["hero"] == h)
                    for k in ("floor", "won", "acts", "joy", "cap", "branch_cap")
                }
                for h in HEROES
            }
            record = dict(
                step=i + 1,
                source=initial,
                phase=stage,
                cells=cells,
                counts=extra,
                **stats,
            )
            print(encode(record), file=log, flush=True)
            if i + 1 in (FIRST, (FIRST + END) // 2, END) and not smoke:
                weights[str(i + 1)] = checkpoint(actor, path(arm, i + 1))
            if i % 8 == 7 or i == 0 or smoke:
                print(
                    arm,
                    i + 1,
                    stage,
                    [round(v["floor"] / 16, 2) for v in cells.values()],
                    stats["maxerr"],
                    stats["steps"],
                    flush=True,
                )
    if hashes() != source:
        raise ValueError("training source changed")
    out = {
        "arm": arm,
        "seed": SEED,
        "targets": digest(BASE / "targets.npz") if aux else None,
        "temperatures": list(TEMP[mode]),
        "credit": weight,
        "source": source,
        "prefix": initial_actor["tensors"][str(FIRST)],
        "weights": weights,
        "tensors": {k: digest(root / ("step" + k) / "scratch.pt") for k in weights},
        "history": digest(root / "train.jsonl"),
        "steps": END - FIRST,
    }
    (root / "training.json").write_text(encode(out))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), "smoke" in sys.argv[3:])
