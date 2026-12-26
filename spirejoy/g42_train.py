"""Continue scratch self-play, comparing private combat updates to joint PPO."""

import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, encode, identity
from g26_train import checkpoint
from g27_train import pack, update
from g28_train import metrics, tactical
from g32_train import rehearsal
from g40_build import BIN as LATE
from g41_play import collect
from g41_resume import make, require, snapshot
from g41_train import hashes as inherited
from g41_train import shaped, strict
from g42_bank import BIN, OUT, PRE, bank, source
from g42_config import ARMS, BASE, STARTS, STEPS, practice, private
from g42_drill import drill
from g42_late import pairs, run
from v8_collect import digest


def hashes(arm):
    files = [
        "GRAPH42_PLAN.md",
        "g42_config.py",
        "g42_train.py",
        "g42_bank.py",
        "g42_drill.py",
        "g42_late.py",
        "g39_drill.py",
        "results/graph41.json",
        PRE.parent / "base.pt",
        BIN,
        LATE,
    ]
    if practice(arm):
        files.append(OUT / "bank.json")
    return {**inherited(), **{str(k): digest(Path(k)) for k in files}}


def load(arm):
    net, opt = make()
    p = PRE.parent / "base.pt"
    if digest(p) != json.loads((PRE.parent / "complete.json").read_text())["adam"]:
        raise ValueError("unverified Adam snapshot")
    d = torch.load(p, map_location="cpu", weights_only=True)
    net.load_state_dict(d["policy"])
    require(net, PRE)
    opt.load_state_dict(d["adam"])
    if arm == "combat":
        for k, v in net.named_parameters():
            v.requires_grad_(private(k))
    return net, opt


def practice_jobs(starts, root, i):
    bosses = []
    late = []
    for h in HEROES:
        group = starts[h]["boss"]
        bosses.append(
            (root / "current", h, group[i % len(group)], root / f"{h}-boss.bin")
        )
        group = starts[h]["late"]
        for stream in (1, 2):
            late.append(
                (
                    root / "current",
                    h,
                    group[i % len(group)],
                    2 * i + stream,
                    root / f"{h}-{stream}-tail.bin",
                )
            )
    return bosses, late


def optimize(net, opt, data, arm, drills, tails):
    main = [x[0] for x in data]
    panels = [r for x in data for r in x[1]]
    extra = [r for x in data for r in x[2]]
    batches, stats = pack(shaped(main, 1.0), "joint")
    stats.update(
        maxerr=0.0,
        steps=0,
        kl=0.0,
        combat=metrics(panels),
        practice=sum((x[3] for x in data), Counter()),
    )
    batches.extend(tactical(panels))
    batches.extend((*g[:-1], 0.30 / 0.12 * g[-1]) for g in rehearsal(extra))
    if practice(arm):
        stats["drills"] = sum((r[1] for r in drills), Counter())
        bonus = [r for x in drills for r in x[0]]
        batches.extend((*g[:-1], 0.45 / 0.12 * g[-1]) for g in rehearsal(bonus))
        suffix, info = pairs(tails, 1.0)
        if info.get("excluded") or info["paths"] != 4:
            raise ValueError("incomplete suffix")
        late, detail = pack(suffix, "joint")
        batches.extend((*g[:-1], 0.5 * g[-1]) for g in late)
        stats["late"] = dict(info, signal=detail["informative"])
    if arm == "combat":
        batches = [b for b in batches if b[0].is_combat.all()]
    for epoch in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for b, e, z, m, logp, old, w, adv, coef in batches:
            pred = net(b, e).masked_fill(~m, -1e7)
            if not epoch:
                stats["maxerr"] = max(
                    stats["maxerr"], float((pred.detach() - z).abs().max())
                )
            delta = pred.log_softmax(1) - logp
            rho = delta.exp()
            loss = (
                -coef * (w * torch.minimum(rho * adv, rho.clamp(0.8, 1.2) * adv)).sum()
            )
            loss.backward()
            kl += float((-delta.detach() * old).sum()) * coef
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


def restore(root, net, opt, protocol):
    if (root / "complete.json").exists() or json.loads(
        (root / "protocol.json").read_text()
    ) != protocol:
        raise ValueError("completed run or incompatible inputs")
    data = torch.load(root / "latest.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(data["policy"])
    opt.load_state_dict(data["adam"])
    return data["log"]


def persist(root, net, opt, lines):
    tmp = root / "pending.pt"
    torch.save(
        {"policy": net.state_dict(), "adam": opt.state_dict(), "log": lines}, tmp
    )
    tmp.replace(root / "latest.pt")


def train(arm, workers, resume=False):
    if arm not in ARMS:
        raise ValueError(arm)
    root = OUT / arm
    config = {
        "start": source()["model"],
        "source": hashes(arm),
        "arm": arm,
        "steps": STEPS,
    }
    starts = bank() if practice(arm) else None
    net, opt = load(arm)
    root.mkdir(parents=True, exist_ok=resume)
    if resume:
        lines = restore(root, net, opt, config)
    else:
        lines = []
        (root / "protocol.json").write_text(encode(config))
        persist(root, net, opt, lines)
    with ThreadPoolExecutor(workers) as pool, (root / "history.jsonl").open("w") as f:
        for line in lines:
            print(line, file=f)
        for i in range(len(lines), STEPS):
            before = net.export(root / "current")
            if i == 0 and before != config["start"]:
                raise ValueError("unmatched starting model")
            if arm == "win":
                main = list(pool.map(strict, jobs(i, root)))
                stats = update(net, opt, main, "win")
            else:
                data = list(pool.map(lambda j: collect(*j), jobs(i, root)))
                main = [x[0] for x in data]
                bosses, tails = practice_jobs(starts, root, i) if starts else ([], [])
                stats = optimize(
                    net,
                    opt,
                    data,
                    arm,
                    list(pool.map(drill, bosses)),
                    list(pool.map(run, tails)),
                )
            if any(r["cap"] for r, _ in main):
                raise ValueError("capped trajectory")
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
                    i + 1,
                    [round(x["floor"] / (2 * STARTS), 2) for x in cells.values()],
                    stats.get("drills", {}).get("success", 0),
                    flush=True,
                )
            if (i + 1) % 16 == 0:
                checkpoint(net, root / f"step{i + 1}")
    if hashes(arm) != config["source"]:
        raise ValueError("inputs changed")
    snapshot(net, opt, root / "base.pt")
    (root / "complete.json").write_text(
        encode(
            {"adam": digest(root / "base.pt"), "model": identity(root / f"step{STEPS}")}
        )
    )


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]), "--resume" in sys.argv)
