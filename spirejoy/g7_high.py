"""Exploratory fixed 4x gain during optimization. Backtrack the adapter step only."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g7_fit import (
    BUDGET,
    GRAPH,
    PACKAGE,
    RATES,
    START,
    STEPS,
    actor_files,
    attach,
    augment,
    config,
    effect,
    load,
    order,
    parent,
    safe,
    signature,
    step,
    suffixes,
    targets,
)
from g7_run import (
    ARMS,
    OUT,
    ROLES,
    ROOT,
    STARTS,
    check,
    digest,
    episode,
    write,
)

HIGH = "fixed7"
NAME = "fixed"
PLAN = {
    "scale": 4.0,
    "budget": list(BUDGET),
    "starts": STARTS,
    "reference": ["w", "plain", "active", "double"],
    "outcomes": ["high", "wins", "with_transfer"],
    "analysis": "exploratory after active",
}
EXTRA = Path("results/graph7-extra.json")


def train():
    import torch

    from kg_run import TRAIN, read
    from kg_run import check as old
    from loom_net import groups

    torch.set_num_threads(3)
    write(OUT / "fixed-plan.json", PLAN)
    net = parent()
    parts, _, pay, logs = load(net)
    targets(parts, pay, suffixes(logs), 1)
    menus = {}
    src = old("parent", 0, True)
    for h, role in enumerate(ROLES):
        for s in TRAIN:
            (g,) = read(src / f"{role}-{s}.gz")
            for (act, _, offers, _, i), (j, deck, _, _) in zip(
                g["picks"], g["kg"], strict=True
            ):
                if i != j:
                    raise ValueError("order")
                menus[(h, s), i] = deck, offers, act
    data = [attach(b, menus) if not b["route"] else b for b in parts]
    draft = [b for b in data if not b["route"]]
    w = torch.nn.Parameter(torch.zeros(10, 256))
    opt = torch.optim.Adam(
        [{"params": v, "lr": RATES[k]} for k, v in groups(net).items()]
        + [{"params": [w], "lr": 0.01}]
    )
    gain = PLAN["scale"]
    history = []
    fraction = 1.0
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        update = j < STEPS
        row = step(net, [augment(b, w, gain) for b in data], update)
        if (not j and row["max_log_error"] > 0.003) or not safe(row):
            raise ValueError((j, row))
        if update:
            row["ppo_grad"] = float(w.grad.norm())
        row.update(
            order=order(net, [augment(b, w, gain) for b in draft], update),
            scale=gain,
            step_fraction=fraction,
            unit=effect(net, draft, w, 1.0),
            adjusted=effect(net, draft, w, gain),
        )
        history.append(row)
        print(j, row, flush=True)
        if update:
            before = w.detach().clone()
            opt.step()
            after = w.detach().clone()
            with torch.no_grad():
                for fraction in (1.0, 0.75, 0.50, 0.375, 0.25, 0.125, 0.0625, 0.0):
                    w.copy_(before.lerp(after, fraction))
                    if (
                        step(net, [augment(b, w, gain) for b in draft], False)[
                            "values"
                        ][0][1]
                        <= BUDGET[j]
                    ):
                        break
                else:
                    raise ValueError("KL cap")
    out = ROOT / HIGH
    out.mkdir(exist_ok=True)
    files = actor_files(out)
    for i, path in enumerate(files):
        net.export(path, i == 1, HIGH, draft=i == 2)
    torch.save({"model": net.state_dict(), "adapter": w.detach()}, out / "joint.pt")
    write(
        out / "relation.json",
        {"projection": w.detach().tolist(), "scale": gain, "rotate": False},
    )
    write(
        out / "summary.json",
        {
            "actors": list(map(digest, files)),
            "start": digest(START),
            "model": digest(PACKAGE),
            "source": [
                digest(Path(f))
                for f in (__file__, "g7_fit.py", "g4_data.py", "g6_run.py")
            ],
            "inputs": config("parent", 0, True),
            "graph": digest(GRAPH),
            "collection": signature(),
            "data": logs,
            "relation": digest(out / "relation.json"),
            "history": history,
        },
    )


def simulate():
    if json.loads((OUT / "fixed-plan.json").read_text()) != PLAN:
        raise ValueError("changed plan")
    ARMS[NAME] = HIGH
    spec = check(NAME)
    if spec["scale"] != PLAN["scale"]:
        raise ValueError("wrong scale")
    with ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                episode, [(OUT / NAME, HIGH, spec, h, s) for s in STARTS for h in ROLES]
            )
        )
    check(NAME)


if __name__ == "__main__":
    import sys

    if "--reuse" not in sys.argv:
        train()
    simulate()
