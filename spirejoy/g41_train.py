"""Matched fine-tuning with a shared prefix and temporary or persistent practice."""

import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_train import checkpoint
from g27_train import pack, update
from g28_train import metrics, tactical
from g31_fresh import advantage_changes, suppress_victory
from g31_fresh import collect as regular
from g32_train import rehearsal
from g37_credit import adjust
from g40_fresh import PRETRAIN
from g40_fresh import hashes as original
from g41_play import BIN, collect
from g41_resume import NEW, OUT, jobs, make, require, snapshot
from v8_collect import digest

RANGES = {"shared": (0, 64), "fade": (64, 128), "hold": (64, 128)}


def hashes():
    return {
        **original(),
        **{
            str(p): digest(Path(p))
            for p in (
                "g41_resume.py",
                "g41_train.py",
                "g41_play.py",
                "GRAPH41_PLAN.md",
                "g32_train.py",
                "g28_train.py",
                "g32_rollout.py",
                "g32_probe.py",
                "g37_credit.py",
                "joyrm/hard35.py",
                BIN,
            )
        },
    }


def strength(arm, step):
    if arm not in RANGES or not RANGES[arm][0] < step <= RANGES[arm][1]:
        raise ValueError("invalid schedule")
    return max(0.0, (96 - step) / 32) if arm == "fade" else 1.0


def shaped(episodes, a):
    return [
        (
            adjust(g, a),
            [
                dict(r, branches=[adjust(v, a) for v in r["branches"]])
                if "branches" in r
                else r
                for r in rows
            ],
        )
        for g, rows in episodes
    ]


def assisted(net, opt, data, a):
    main = [v[0] for v in data]
    panels = [r for x in data for r in x[1]]
    extras = [r for x in data for r in x[2]]
    batches, stats = pack(shaped(main, a), "joint")
    stats.update(
        maxerr=0.0,
        steps=0,
        kl=0.0,
        combat=metrics(panels),
        practice=sum((x[3] for x in data), Counter()),
    )
    batches.extend((*g[:-1], a * g[-1]) for g in tactical(panels))
    batches.extend((*g[:-1], a * 0.30 / 0.12 * g[-1]) for g in rehearsal(extras))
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


def strict(job):
    return regular(*job, full=True)


def verify_pair(data, ref):
    for (v, rows), (g, other) in zip(data, ref, strict=True):
        if v != g or len(rows) != len(other):
            raise ValueError("natural trajectories differ")
        for r, s in zip(rows, other, strict=True):
            if (
                any(
                    r.get(k) != s.get(k)
                    for k in ("a", "n_classes", "index", "branches", "edge")
                )
                or not (r["logits"] == s["logits"]).all()
            ):
                raise ValueError("actions or suffix changed")


def restore(arm):
    base = OUT / ("replay" if arm == "shared" else "shared") / "base.pt"
    parent = NEW["joy40"] if arm == "shared" else OUT / "shared/step64"
    net, opt = make()
    state = torch.load(base, map_location="cpu", weights_only=True)
    net.load_state_dict(state["policy"])
    opt.load_state_dict(state["adam"])
    require(net, parent)
    if (
        arm != "shared"
        and digest(base)
        != json.loads((base.parent / "complete.json").read_text())["adam"]
    ):
        raise ValueError("changed optimizer")
    return net, opt, parent, digest(base)


def train(arm, workers):
    start, stop = RANGES[arm]
    net, opt, parent, adam = restore(arm)
    root = OUT / arm
    root.mkdir(parents=True, exist_ok=False)
    inputs = hashes()
    protocol = {"arm": arm, "source": inputs, "parent": identity(parent), "adam": adam}
    (root / "protocol.json").write_text(json.dumps(protocol))
    with ThreadPoolExecutor(workers) as pool, (root / "history.jsonl").open("x") as log:
        for i in range(start, stop):
            policy = net.export(root / "current")
            if i == start and policy != identity(parent):
                raise ValueError("changed parent")
            a = strength(arm, i + 1)
            batch = jobs(PRETRAIN + i, root)
            if a:
                data = list(pool.map(lambda x: collect(*x), batch))
                main = [x[0] for x in data]
                if i == 0:
                    verify_pair(main, list(pool.map(strict, batch)))
            else:
                main = list(pool.map(strict, batch))
            if any(g["cap"] for g, _ in main):
                raise ValueError("capped training trajectory")
            stats = (
                assisted(net, opt, data, a) if a else update(net, opt, main, "joint")
            )
            cells = {
                h: {
                    k: sum(r[k] for r, _ in main if r["hero"] == h)
                    for k in ("won", "floor", "joy", "acts", "cap")
                }
                for h in HEROES
            }
            count = (
                advantage_changes(suppress_victory(main), main)
                if any(r["won"] for r, _ in main) or stats["winning_options"]
                else 0
            )
            entry = dict(
                step=i + 1, alpha=a, policy=policy, cells=cells, changed=count, **stats
            )
            print(json.dumps(entry, allow_nan=False), file=log, flush=True)
            if (i + 1) % 8 == 0:
                print(
                    i + 1,
                    a,
                    [round(x["floor"] / 16, 2) for x in cells.values()],
                    flush=True,
                )
            if (i + 1) % 16 == 0:
                checkpoint(net, root / f"step{i + 1}")
    if hashes() != inputs:
        raise ValueError("training inputs changed")
    snapshot(net, opt, root / "base.pt")
    (root / "complete.json").write_text(
        json.dumps(
            {"adam": digest(root / "base.pt"), "model": identity(root / f"step{stop}")}
        )
    )


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
