"""Two-stage on-policy continuation with or without self-play restarts."""

import sys
from concurrent.futures import ThreadPoolExecutor

import torch

from g26_eval import encode, identity
from g26_train import checkpoint
from g60_rows import policy
from g61_policy import info as previous
from g61_stages import validate
from g62_schedule import stamp
from g62_train import account
from g63_collect import collect
from g63_policy import BASE, REGIMES, STEPS, info, parent, source
from g63_ppo import update
from g63_schedule import get, schedule, tasks
from v8_collect import digest


def run(arm, n, smoke=False):
    if arm not in REGIMES:
        raise ValueError(arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    previous("victory")
    validate()
    src = source()
    plan = schedule(get())
    initial = parent(arm)
    actor = policy("unit")
    actor.load_state_dict(torch.load(initial / "scratch.pt", weights_only=True))
    root = BASE / ("smoke" if smoke else arm)
    root.mkdir(parents=True, exist_ok=smoke)
    weights = {"0": checkpoint(actor, root / "step0")}
    if weights["0"] != identity(initial):
        raise ValueError("incorrect start")
    opt = torch.optim.Adam(
        [p for p in actor.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    phase = "win" if arm in ("win", "win2") else "joint"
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
            stats = update(actor, opt, data, phase, REGIMES[arm][1])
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
            if i + 1 in (16, STEPS):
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
        "prefix": digest(initial / "scratch.pt"),
        "weights": weights,
        "tensors": {k: digest(root / ("step" + k) / "scratch.pt") for k in weights},
        "history": digest(root / "train.jsonl"),
    }
    (root / "training.json").write_text(encode(out))
    if not smoke:
        info(arm)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), "smoke" in sys.argv[3:])
