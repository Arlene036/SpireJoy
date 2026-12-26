"""Train both shared-actor towers from scratch-lineage Adam checkpoints."""

import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, encode, identity
from g26_train import checkpoint
from g27_train import pack
from g28_train import tactical
from g32_train import rehearsal
from g41_resume import make, require, snapshot
from g42_bank import bank
from g42_drill import drill
from g42_late import pairs, run
from g42_train import hashes, persist, practice_jobs, restore
from g43_build import BIN
from g43_design import BASE, JOY, OUT, STARTS, STEPS, assisted, multiplier, parent
from g43_play import collect
from g43_rank import loss, targets
from v8_collect import digest


def initial(arm):
    pre = parent(arm)
    return Path("runs/g41/replay/base.pt") if pre == JOY else pre.parent / "base.pt"


def config(arm):
    files = [
        BIN,
        initial(arm),
        "GRAPH43_PLAN.md",
        "g43_build.py",
        "g43_design.py",
        "g43_play.py",
        "g43_train.py",
        "g43_rank.py",
        "results/graph42.json",
        parent(arm) / "scratch.pt",
    ]
    inputs = {**hashes("joint"), **{str(k): digest(Path(k)) for k in files}}
    return {
        "start": identity(parent(arm)),
        "source": inputs,
        "arm": arm,
        "steps": STEPS,
    }


def load(arm):
    pre = parent(arm)
    key = "joy42" if pre == JOY else "joint42"
    if json.loads(Path("results/graph42.json").read_text())["locks"][key][
        "model"
    ] != identity(pre):
        raise ValueError("actor mismatch")
    if pre != JOY and json.loads((pre.parent / "complete.json").read_text())[
        "adam"
    ] != digest(initial(arm)):
        raise ValueError("wrong moments")
    net, opt = make()
    d = torch.load(initial(arm), map_location="cpu", weights_only=True)
    net.load_state_dict(d["policy"])
    require(net, pre)
    opt.load_state_dict(d["adam"])
    return net, opt


def optimize(net, opt, data, arm, drills, tails):
    main, rank, counts = targets(data, arm)
    groups, stats = pack(main, "win" if arm == "victory" else "joint")
    stats.update(
        kl=0.0,
        maxerr=0.0,
        steps=0,
        rank=counts,
        practice=sum((x[3] for x in data), Counter()),
        rank_loss=0.0,
    )
    if stats["sweeps"] != counts["menus"] or stats["options"] != counts["candidates"]:
        raise ValueError("omitted menu")
    if arm == "victory" and not (stats["informative"] or stats["distinct"]):
        return stats
    if assisted(arm):
        groups.extend(tactical([r for x in data for r in x[1]]))
        for weight, extra in [
            (0.30, [r for x in data for r in x[2]]),
            (0.45, [r for x in drills for r in x[0]]),
        ]:
            groups.extend((*g[:-1], weight / 0.12 * g[-1]) for g in rehearsal(extra))
        stats["drills"] = sum((d[1] for d in drills), Counter())
        suffix, info = pairs(tails, 1.0)
        if info.get("excluded") or info["paths"] != 4:
            raise ValueError("invalid tail")
        late, _ = pack(suffix, "joint")
        groups.extend((*g[:-1], 0.5 * g[-1]) for g in late)
        stats["late"] = info
    for epoch in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for b, e, z, m, logp, old, w, adv, coef in groups:
            pred = net(b, e).masked_fill(~m, -1e7)
            if not epoch:
                stats["maxerr"] = max(
                    stats["maxerr"], float((pred.detach() - z).abs().max())
                )
            delta = pred.log_softmax(1) - logp
            rho = delta.exp()
            ppo = (
                -coef * (w * torch.minimum(rho * adv, rho.clamp(0.8, 1.2) * adv)).sum()
            )
            ppo.backward()
            kl += float((-delta.detach() * old).sum()) * coef
        if rank is not None:
            b, e, z, m, ix, weights = rank
            scores = net(b, e).masked_fill(~m, -1e7)
            term = loss(scores, ix, weights)
            if not epoch:
                stats["rank_loss"] = float(term.detach())
                stats["maxerr"] = max(
                    stats["maxerr"], float((scores.detach() - z).abs().max())
                )
            if multiplier(arm):
                (term * multiplier(arm)).backward()
        stats["kl"] = kl
        if stats["maxerr"] > 5e-4 or not math.isfinite(kl):
            raise ValueError("policy replay mismatch")
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats


def jobs(i, root):
    return [
        (
            root / "current",
            h,
            BASE + i * STARTS + n,
            s,
            root / f"{n}-{h}-{s}.bin",
            s == 1,
        )
        for n in range(STARTS)
        for h in HEROES
        for s in (1, 2)
    ]


def train(arm, workers, resume=False):
    protocol = config(arm)
    root = OUT / arm
    net, opt = load(arm)
    starts = bank() if assisted(arm) else None
    root.mkdir(parents=True, exist_ok=resume)
    if resume:
        lines = restore(root, net, opt, protocol)
    else:
        lines = []
        (root / "protocol.json").write_text(encode(protocol))
        persist(root, net, opt, lines)
    with ThreadPoolExecutor(workers) as pool, (root / "history.jsonl").open("w") as f:
        for line in lines:
            print(line, file=f)
        for i in range(len(lines), STEPS):
            before = net.export(root / "current")
            if i == 0 and before != protocol["start"]:
                raise ValueError("wrong start")
            bosses, tails = practice_jobs(starts, root, i + 96) if starts else ([], [])
            work = list(
                pool.map(lambda j: collect(*j, assist=assisted(arm)), jobs(i, root))
            )
            main = [x[0] for x in work]
            if any(r["cap"] for r, _ in main):
                raise ValueError("capped run")
            stats = optimize(
                net,
                opt,
                work,
                arm,
                list(pool.map(drill, bosses)),
                list(pool.map(run, tails)),
            )
            cells = {
                h: {
                    k: sum(r[k] for r, _ in main if r["hero"] == h)
                    for k in ("won", "floor", "joy", "acts", "cleared")
                }
                for h in HEROES
            }
            line = encode(dict(step=i + 1, start=before, cells=cells, **stats))
            print(line, file=f, flush=True)
            lines.append(line)
            if (i + 1) % 4 == 0:
                persist(root, net, opt, lines)
                print(
                    arm,
                    i + 1,
                    [x["floor"] / 8 for x in cells.values()],
                    stats["rank"].get("pairs", 0),
                    stats["rank_loss"],
                    flush=True,
                )
            if (i + 1) % 16 == 0:
                checkpoint(net, root / f"step{i + 1}")
    if protocol != config(arm):
        raise ValueError("inputs changed")
    snapshot(net, opt, root / "base.pt")
    (root / "complete.json").write_text(
        encode(
            {"adam": digest(root / "base.pt"), "model": identity(root / f"step{STEPS}")}
        )
    )


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]), "--resume" in sys.argv)
