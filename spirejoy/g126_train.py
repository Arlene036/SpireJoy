"""Late-floor curriculum. Both arms inherit one scratch actor and the same draft sweeps."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import torch

import g125_train as fit
import g126_bank as bank
from g26_eval import HEROES, encode, identity
from g26_model import batch
from g56_policy import offset
from g76_train import read_net
from g126_collect import MARK, REPS, stem, verified
from g126_play import ARMS, NEW, TEST, folder
from joyrm.frontier126 import advantages, evaluate
from v8_collect import digest
from v9_data import decode

MODULES = fit.MODULES
PARENT = folder(ARMS["parent"])
OUT = Path("results/graph126-training.json")
ANCESTOR = Path("results/graph125-training.json")
LR = {k: 2 * v for k, v in fit.LR.items()}
BUDGET = 10
WIDTH = 8
EPOCHS = 2


def locks():
    a = json.loads(ANCESTOR.read_text())["artifacts"]["joint"]
    if a["tensor"] != digest(PARENT / "scratch.pt") or a["weights"] != identity(PARENT):
        raise ValueError("wrong ancestor")
    return {
        str(f): digest(Path(f))
        for f in (
            ANCESTOR,
            PARENT / "scratch.pt",
            MARK,
            bank.BASE / "train/complete.json",
            "GRAPH126_PLAN.md",
            "g126_collect.py",
            "g126_train.py",
            "g126_bank.py",
            "g126_play.py",
            "joyrm/frontier126.py",
            "joyrm/settled30.py",
            "g125_train.py",
            "g123_bank.py",
            "g118_train.py",
            "g120_train.py",
            "g69_policy.py",
            "g74_model.py",
            "g76_train.py",
            "g122_train.py",
            "g117_objective.py",
            "g56_policy.py",
            "v9_data.py",
        )
    }


def items(t, d, i, x):
    path = stem(t, d, i)
    start = len(t["cut"])
    probes = {j: z for j, _, z in x["combat"]}
    drafts = dict(x["draft"])
    rng = Random(f"{d}:{t['hero']}:{t['opening']}:{i}")
    keep = set(rng.sample(sorted(probes), min(BUDGET, len(probes))))
    pos = start
    for r in decode(path):
        j = r["index"]
        if j != pos or [r["dtype"], r["a"], r["n_classes"]] != x["prefix"][j]:
            raise ValueError("wrong start or forced action")
        pos += 1
        if r["n_classes"] < 2 or r["dtype"] in (9, 15):
            continue
        if not r["sample"]:
            raise ValueError("non-sampled action")
        if r["is_combat"]:
            z = probes.pop(j)
            if j not in keep:
                continue
            edge = np.zeros((r["n_classes"], 10), np.float32)
            edge[:, 0] = offset(z)
            r["edge"] = edge
            tag = "combat"
        elif r["dtype"] == 10:
            r["edge"] = np.asarray(drafts[j], np.float32)
            tag = "draft"
        else:
            tag = "other"
        # Do not retain the entire binary buffer for every selected action.
        yield (
            tag,
            {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in r.items()},
        )
    if probes or pos != len(x["prefix"]):
        raise ValueError("incomplete trace")


def compile_data():
    groups = {h: defaultdict(Counter) for h in HEROES}
    raw = {}
    labels = {}
    for d, t, xs in verified():
        h = t["hero"]
        key = (h, t["opening"], d)
        count = groups[h][f"{d}/act{t['act']}/{t['room']}"]
        count.update(samples=REPS, caps=sum(x["cap"] is not None for x in xs))
        if any(x["cap"] is not None for x in xs):
            count.update(excluded=REPS)
            continue
        rows = [evaluate(x["events"], t["first"], x["won"]) for x in xs]
        values = advantages(rows)
        labels[key] = values
        count.update(
            groups=1,
            starts_passed=sum(r["first"] for r in rows),
            wins=sum(r["won"] for r in rows),
            act3=sum(x["events"][str(len(x["events"]) - 1)]["act"] == 3 for x in xs),
            s_moves=int(any(abs(s) > 1e-10 for s, _ in values)),
            t_moves=int(any(abs(u) > 1e-10 for _, u in values)),
        )
        raw[key] = [list(items(t, d, i, x)) for i, x in enumerate(xs)]
        if len(raw) % 100 == 0:
            print("verified groups", len(raw), flush=True)
    out = {}
    stats = {}
    for h in HEROES:
        keys = [k for k in labels if k[0] == h]
        scores = np.array([labels[k] for k in keys])
        rms = np.sqrt((scores**2).mean(axis=(0, 1)))
        if not (rms > 1e-9).all():
            raise ValueError("no signal")
        a, b = (scores / rms).transpose(2, 0, 1)
        u = a + b
        mixed = u / np.sqrt((u * u).mean())
        stats[h] = {
            "levels": groups[h],
            "rms": rms.tolist(),
            "correlation": float((a * b).mean()),
            "opposite_signs": int((a * mixed < -1e-10).sum()),
            "groups": len(keys),
        }
        for k, s, j in zip(keys, a, mixed, strict=True):
            out[k] = list(zip(s.tolist(), j.tolist(), strict=True))
    return raw, out, stats


def minibatch(starts, raw, adv):
    by = defaultdict(list)
    for k in starts:
        for rows, vals in zip(raw[k], adv[k], strict=True):
            for tag, r in rows:
                by[tag].append((r, vals))
    for tag, records in by.items():
        records.sort(key=lambda p: p[0]["n_tok"])
        for i in range(0, len(records), fit.CHUNK):
            rows, v = zip(*records[i : i + fit.CHUNK], strict=True)
            b, e, z, m = batch(rows)
            a = torch.tensor([r["a"] for r in rows], dtype=torch.long)
            yield tag, b, e, z, m, a, torch.tensor(v, dtype=torch.float32), len(records)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = locks()
    ref = read_net(PARENT).requires_grad_(False)
    with (
        patch.multiple(fit, TEST=TEST, SEEDS=[]),
        patch.object(fit.bank, "rows", lambda part: bank.rows()),
    ):
        pools, meta = fit.forks(ref)
    print("draft", meta, flush=True)
    raw, adv, stats = compile_data()
    print("group counts", encode(stats), flush=True)
    nets = {k: read_net(PARENT) for k in NEW}
    with patch.object(fit, "LR", LR):
        opts = {k: fit.optimizer(net) for k, net in nets.items()}
    errors = Counter()
    logs = []
    for epoch in range(EPOCHS):
        rng = Random(126000 + epoch)
        order = list(raw)
        rng.shuffle(order)
        for p in pools.values():
            rng.shuffle(p)
        counts = Counter()
        totals = {k: defaultdict(lambda: np.zeros(3)) for k in NEW}
        for i in range(0, len(order), WIDTH):
            group = [
                p[(12 * (i // WIDTH) + j) % len(p)]
                for p in pools.values()
                for j in range(12)
            ]
            with patch.object(fit, "minibatch", minibatch):
                fit.step(
                    epoch,
                    order[i : i + WIDTH],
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
            if i % (WIDTH * 10) == 0:
                print(
                    "epoch",
                    epoch + 1,
                    "step",
                    i // WIDTH + 1,
                    counts,
                    errors,
                    flush=True,
                )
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
    if start != locks() or logs[0]["rows"] != logs[1]["rows"]:
        raise ValueError("changed input")
    with patch.object(fit, "folder", folder):
        artifacts = {k: fit.save(net, ref, k) for k, net in nets.items()}
    OUT.write_text(
        encode(
            {
                "inputs": start,
                "forks": meta,
                "groups": stats,
                "epochs": logs,
                "lr": LR,
                "mix": fit.MIX,
                "steps": EPOCHS * ((len(raw) + WIDTH - 1) // WIDTH),
                "artifacts": artifacts,
                "max_error": errors,
            }
        )
        + "\n"
    )
    print(artifacts)


if __name__ == "__main__":
    main()
