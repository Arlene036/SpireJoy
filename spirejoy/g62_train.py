"""Two-stage on-policy continuation with or without self-play restarts."""

import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch

from g26_eval import encode, identity
from g26_train import checkpoint
from g27_train import update
from g31_fresh import suppress_victory
from g60_rows import policy
from g61_policy import info as previous
from g61_stages import validate
from g62_collect import collect
from g62_policy import BASE, REGIMES, STEPS, info, parent, source
from g62_schedule import get, schedule, stamp, tasks
from v8_collect import digest


def account(data):
    cells = defaultdict(Counter)
    for (a, rows), (b, other) in zip(data[::2], data[1::2], strict=True):
        if (a["kind"], a["hero"], a["opening"], a["restart"]) != (
            b["kind"],
            b["hero"],
            b["opening"],
            b["restart"],
        ):
            raise ValueError("mismatched pair")
        key = a["hero"] + "/" + a["kind"]
        t = cells[key]
        t.update(pairs=1, different=int(a["won"] != b["won"]))
        for m, items in ((a, rows), (b, other)):
            t.update(
                wins=m["won"],
                fork_wins=m["fork_wins"],
                fork_different=int(m["fork_varies"]),
                resets=int(m["restart"] > 0),
                forced=m["restart"],
                decisions=len(items),
                caps=m["cap"] + m["branch_cap"],
            )
            for r in items:
                if r["index"] < m["restart"]:
                    raise ValueError("forced row used")
                if "branches" in r:
                    family = "combat" if r["is_combat"] else "draft"
                    t[family] += 1
                    t[family + "_options"] += len(r["branches"])
    return dict(cells)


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
    phase = "win" if arm in ("win", "pure") else "joint"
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
            used = suppress_victory(data) if arm == "joy" else data
            stats = update(actor, opt, used, phase)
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
