"""Two-stage on-policy continuation with or without self-play restarts."""

import sys
from concurrent.futures import ThreadPoolExecutor

import torch

from g26_eval import encode
from g26_train import checkpoint
from g62_schedule import stamp
from g62_train import account
from g64_collect import collect
from g64_schedule import get
from g65_policy import BASE, PRE, REGIMES, STEPS, birth, info, source
from g65_ppo import update
from g65_schedule import schedule, tasks
from v8_collect import digest


def run(arm, n, smoke=False):
    if arm not in REGIMES:
        raise ValueError(arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = source()
    plan = schedule(get())
    actor = birth(arm)
    root = BASE / ("smoke" if smoke else arm)
    root.mkdir(parents=True, exist_ok=smoke)
    weights = {"0": checkpoint(actor, root / "step0")}
    opt = torch.optim.Adam(
        [p for p in actor.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    folder = root / "current"
    with (
        ThreadPoolExecutor(n) as pool,
        (root / "train.jsonl").open("w" if smoke else "x") as log,
    ):
        for i in range(1 if smoke else STEPS):
            before = actor.export(folder)
            batch = tasks(arm, folder, plan, i)
            data = list(pool.map(collect, batch))
            counts = account(data)
            stats = update(actor, opt, data, arm, i < PRE)
            stats.update(
                step=i + 1,
                source=before,
                cells=counts,
                signals=[
                    j
                    for j, ((a, _), (b, _)) in enumerate(
                        zip(data[::2], data[1::2], strict=True)
                    )
                    if a["won"] != b["won"] or a["fork_varies"] or b["fork_varies"]
                ],
            )
            print(encode(stats), file=log, flush=True)
            if i + 1 in (16, PRE, STEPS):
                weights[str(i + 1)] = checkpoint(actor, root / f"step{i + 1}")
            if i % 4 == 3 or not i or stats["signals"]:
                print(
                    arm,
                    i + 1,
                    sum(c["wins"] for c in counts.values()),
                    stats["winning_options"],
                    len(stats["signals"]),
                    stats["steps"],
                    stats["maxerr"],
                    flush=True,
                )
    if src != source():
        raise ValueError("changed sources")
    out = {
        "arm": arm,
        "source": src,
        "schedule": stamp(plan),
        "design": "menu65",
        "weights": weights,
        "tensors": {k: digest(root / ("step" + k) / "scratch.pt") for k in weights},
        "history": digest(root / "train.jsonl"),
    }
    (root / "pending").write_text(encode(out))
    (root / "pending").replace(root / "training.json")
    if not smoke:
        info(arm)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), "smoke" in sys.argv[3:])
