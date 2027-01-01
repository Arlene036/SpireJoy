"""Update the shared block and both towers on the same autonomous sibling groups."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
import torch

import g124_bank as bank
from g26_eval import HEROES, encode, identity
from g26_model import batch
from g26_train import checkpoint
from g69_policy import policy
from g76_train import read_net
from g118_train import teacher
from g120_train import SCOPES, distribution, replay
from g122_train import objective
from g125_collect import MARK, REPS, SEEDS
from g125_data import compile_data, items
from g125_play import ARMS, NEW, TEST, folder
from v8_collect import digest

PARENT = folder(ARMS["parent"])
OUT = Path("results/graph125-training.json")
ANCESTOR = Path("results/graph123-training.json")
MODULES = {"shared": ("base.blocks.0.",), "build": SCOPES[10], "combat": SCOPES[1]}
LR = {"shared": 0.00004, "build": 0.00015, "combat": 0.00015}
MIX = {"combat": 0.50, "draft": 0.25, "other": 0.15, "fork": 0.10}
EPOCHS = 2
CHUNK = 80


def locks():
    a = json.loads(ANCESTOR.read_text())["artifacts"]["joint"]
    if a["tensor"] != digest(PARENT / "scratch.pt") or a["weights"] != identity(PARENT):
        raise ValueError("wrong scratch ancestor")
    return {
        str(f): digest(Path(f))
        for f in (
            ANCESTOR,
            PARENT / "scratch.pt",
            MARK,
            bank.BASE / "train/complete.json",
            "GRAPH125_PLAN.md",
            "g125_collect.py",
            "g125_train.py",
            "g125_data.py",
            "joyrm/sequence125.py",
            "joyrm/streak124.py",
            "joyrm/settled30.py",
            "g124_bank.py",
            "g69_policy.py",
            "g74_model.py",
            "g76_train.py",
            "g122_train.py",
            "g117_objective.py",
        )
    }


def survival(x):
    return sum(
        w * x[:, :, bank.FIELDS.index(k)]
        for w, k in ((0.50, "three"), (0.25, "stage"), (0.25, "clear"))
    )


def forks(ref):
    data = list(bank.rows("train"))
    if {r["opening"] for r in data}.intersection(TEST + SEEDS):
        raise ValueError("overlap")
    _, err = replay(ref, data, True)
    targets = [survival(r["results"]).mean(0) for r in data]
    tau = float(np.sqrt(fmean(float(v.var()) for v in targets)))
    pools = {h: [] for h in HEROES}
    for r, v in zip(data, targets, strict=True):
        r["target"] = teacher(r["prob"].astype(float), v, tau)
        pools[r["hero"]].append(r)
    return pools, {
        "menus": len(data),
        "options": sum(r["n_classes"] for r in data),
        "repetitions": bank.REPS,
        "tau": tau,
        "max_error": err,
    }


def optimizer(net):
    net.requires_grad_(False)
    groups = []
    for k, scope in MODULES.items():
        ps = [
            p.requires_grad_(True)
            for n, p in net.named_parameters()
            if n.startswith(scope)
        ]
        if not ps:
            raise ValueError(k)
        groups.append({"params": ps, "lr": LR[k]})
    return torch.optim.Adam(groups, eps=1e-6)


def aux(net, group):
    logp, m, _, _ = distribution(net, group)
    q = torch.tensor(np.concatenate([r["target"] for r in group]), dtype=torch.float32)
    if len(q) != int(m.sum()):
        raise ValueError("incomplete menu")
    return (q * (q.clamp_min(1e-35).log() - logp[m])).sum() / len(group)


def minibatch(starts, raw, adv):
    by = defaultdict(list)
    for s in starts:
        for h in HEROES:
            for i in range(REPS):
                job = (h, s, i)
                for k, r in items(job, raw[job]):
                    by[k].append((r, adv[job]))
    for k in ("combat", "draft", "other"):
        records = sorted(by[k], key=lambda pair: pair[0]["n_tok"])
        for i in range(0, len(records), CHUNK):
            rows, vals = zip(*records[i : i + CHUNK], strict=True)
            b, e, z, m = batch(rows)
            a = torch.tensor([r["a"] for r in rows], dtype=torch.long)
            yield (
                k,
                b,
                e,
                z,
                m,
                a,
                torch.tensor(vals, dtype=torch.float32),
                len(records),
            )


def step(epoch, starts, raw, adv, nets, opts, ref, group, counts, stats, errors):
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    for k, b, e, z, m, a, v, n in minibatch(starts, raw, adv):
        counts[k] += len(a)
        temp = 0.30 if k == "combat" else 1.0
        if not epoch:
            with torch.no_grad():
                err = float((policy(ref, b, e, "split")[0] / temp - z)[m].abs().max())
                if not err < 5e-4:
                    raise ValueError(("sampling mismatch", starts, k, err))
                errors[k] = max(errors[k], err)
        for j, key in enumerate(NEW):
            y = policy(nets[key], b, e, "split")[0] / temp
            loss, info = objective(y, z, m, a, v[:, j])
            (loss * (MIX[k] * len(a) / n)).backward()
            stats[key][k] += np.array(info) * len(a)
    for key, net in nets.items():
        loss = aux(net, group)
        (MIX["fork"] * loss).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 0.5, error_if_nonfinite=True
        )
        opts[key].step()
        stats[key]["step"] += np.array([float(loss.detach()), float(norm), 1.0])


def save(net, ref, k):
    changed = Counter()
    for n, p in net.named_parameters():
        if not torch.equal(p, ref.get_parameter(n)):
            (scope,) = [key for key, prefix in MODULES.items() if n.startswith(prefix)]
            changed[scope] += 1
    if set(changed) != set(MODULES):
        raise ValueError(changed)
    dest = folder(ARMS[k])
    checkpoint(net, dest)
    return {
        "tensor": digest(dest / "scratch.pt"),
        "weights": identity(dest),
        "changed": changed,
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = locks()
    ref = read_net(PARENT).requires_grad_(False)
    pools, meta = forks(ref)
    print("paired forks", meta)
    raw, adv, stats = compile_data()
    print("groups", encode(stats))
    nets = {k: read_net(PARENT) for k in NEW}
    opts = {k: optimizer(net) for k, net in nets.items()}
    errors = Counter()
    logs = []
    for epoch in range(EPOCHS):
        rng = Random(125000 + epoch)
        order = SEEDS.copy()
        rng.shuffle(order)
        for p in pools.values():
            rng.shuffle(p)
        counts = Counter()
        totals = {k: defaultdict(lambda: np.zeros(3)) for k in NEW}
        for i in range(0, len(order), 2):
            group = [p[(6 * i + j) % len(p)] for p in pools.values() for j in range(12)]
            step(
                epoch,
                order[i : i + 2],
                raw,
                adv,
                nets,
                opts,
                ref,
                group,
                counts,
                totals,
                errors,
            )
            if i % 16 == 0:
                print("epoch", epoch + 1, "step", i // 2 + 1, counts, errors)
        logs.append(
            {
                "rows": counts,
                "metrics": {
                    k: {
                        m: (v / (counts[m] if m != "step" else v[-1])).tolist()
                        for m, v in sm.items()
                    }
                    for k, sm in totals.items()
                },
            }
        )
        print(encode(logs[-1]))
    if start != locks() or logs[0]["rows"] != logs[1]["rows"]:
        raise ValueError("input drift")
    artifacts = {k: save(net, ref, k) for k, net in nets.items()}
    OUT.write_text(
        encode(
            {
                "inputs": start,
                "forks": meta,
                "groups": stats,
                "epochs": logs,
                "lr": LR,
                "mix": MIX,
                "steps": EPOCHS * len(SEEDS) // 2,
                "artifacts": artifacts,
                "max_error": errors,
            }
        )
        + "\n"
    )
    print(artifacts)


if __name__ == "__main__":
    main()
