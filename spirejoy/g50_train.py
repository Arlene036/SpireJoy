"""Controlled joint fine-tuning from the verified joy-only residual."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode, identity
from g26_model import batch
from g26_train import checkpoint
from g39_model import Context
from g44_train import Buffer
from g48_train import utility
from g49_bank import BASE as OLD
from g49_play import model
from g49_train import cycle, delta, groups, losses, read, target
from g50_bank import BASE, path, stamp, tasks
from g50_data import OUT, jobs, signature
from v8_collect import digest
from v9_data import decode

NAMES = ("reach", "local", "sequence", "control")
EPOCHS = 8
STEPS = 48
N = 24
FILES = (
    "g50_train.py",
    "g50_data.py",
    "g50_bank.py",
    "g49_train.py",
    "g39_model.py",
    "g48_train.py",
    "g26_model.py",
    "v8_model.py",
)


def stats(rows):
    c = Counter()
    for r in rows:
        t = "draft" if r["dtype"] == 10 else "turn"
        c[f"{r['hero']}_act{r['act']}_{t}"] += 1
        c.update(
            menus=1,
            options=r["n_classes"],
            won=int(np.array(r["returns"])[:, :, 0].sum()),
        )
    return c


def additions():
    manifest = OUT / "complete.json"
    paths = jobs()
    if json.loads((OUT / "source.json").read_text()) != signature() or json.loads(
        manifest.read_text()
    ) != {f.name: digest(OUT / f.name) for f in paths}:
        raise ValueError("incorrect continuation bank")
    rows = []
    for src in paths:
        p = OUT / src.name
        saved = json.loads(p.read_text())
        z = p.with_suffix(".z")
        if saved["digest"] != digest(z) or saved["parent"] != digest(src):
            raise ValueError("mismatched trace")
        for r in decode(Buffer(z)):
            label = saved["menus"].pop(str(r["index"]))
            if (
                r["a"] != label["actual"]
                or r["dtype"] != label["kind"]
                or label["act"] <= 1
            ):
                raise ValueError("wrong decision")
            if label["edge"] is None:
                del label["edge"]
            r.update(label, case=saved["opening"], hero=saved["hero"])
            utility(r, "long")
            rows.append(r)
        if saved["menus"]:
            raise ValueError("missing rows")
    return rows


def trials(split, limit):
    root = BASE / split
    if json.loads((root / "source.json").read_text()) != stamp() or json.loads(
        (root / "complete.json").read_text()
    ) != {str(path(t)): digest(path(t)) for t in tasks(split)}:
        raise ValueError("incorrect search bank")
    rows = []
    rng = np.random.default_rng(5017)
    for t in tasks(split):
        p = path(t)
        data = json.loads(p.read_text())
        if data["digest"] != digest(p.with_suffix(".z")):
            raise ValueError("changed turn data")
        if data["summary"][-1]:
            continue
        plans = data["plans"]
        ix = rng.permutation(len(plans))[:limit]
        selected = {plans[i][0]: plans[i] for i in ix}
        for r in decode(Buffer(p.with_suffix(".z"))):
            if r["index"] not in selected or r["dtype"] != 1:
                continue
            _, _, act, seq, scores, _ = selected[r["index"]]
            if seq[0] != r["a"] or len(scores) != r["n_classes"]:
                raise ValueError("turn anchor changed")
            r.update(hero=t[1], case=t[2], act=act, trial=scores)
            rows.append(r)
    return rows


def centered_gap(q):
    gap = q[:, :, None] - q[:, None, :]
    agree = (gap > 1e-9).all(0) | (gap < -1e-9).all(0)
    return (np.clip(gap.mean(0) / 0.04, -2, 2) * agree).mean(1)


def supervise(r, mode):
    if "trial" in r:
        v = np.array(r["trial"], dtype=float)
        gap = v[:, None] - v[None, :]
        return np.clip(gap / 45.0, -2.0, 2.0).mean(1)
    if mode == "local" and r["dtype"] == 1:
        return centered_gap(utility(r, "short"))
    return target(r, "assisted")


def init():
    info = model("joy49")
    net = Context(True)
    net.load_state_dict(torch.load(OLD / "joy/scratch.pt", weights_only=True))
    if info["transfer"] != identity(OLD / "joy"):
        raise ValueError("different initialization")
    return net


def train(mode, stock, late, tools, source):
    net = init()
    rng = np.random.default_rng(500056)
    fork = stock if mode == "control" else stock + late
    streams = groups(fork)
    turns = [[r for r in tools if r["hero"] == h] for h in HEROES]
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.005)
    targets = {
        id(r): torch.tensor(supervise(r, mode), dtype=torch.float32)
        for r in fork + tools
    }
    history = []
    for epoch in range(EPOCHS):
        schedules = [cycle(g, STEPS * N, rng) for g in streams]
        # Keep the draft rows, step budget and role balance fixed when swapping turn targets.
        aux = [
            cycle(g, STEPS * N // 2, np.random.default_rng(50520 + epoch))
            for g in turns
        ]
        totals = [0.0, 0.0]
        for j in range(STEPS):
            opt.zero_grad(set_to_none=True)
            for tower in (0, 1):
                part = []
                for role in range(2):
                    g = schedules[2 * tower + role]
                    if mode == "sequence" and tower == 0:
                        part.extend(g[j * N : j * N + N // 2])
                        part.extend(aux[role][j * N // 2 : (j + 1) * N // 2])
                    else:
                        part.extend(g[j * N : (j + 1) * N])
                b, e, _, m = batch(part)
                y = torch.nn.utils.rnn.pad_sequence(
                    [targets[id(r)] for r in part], batch_first=True
                )
                z = delta(net, b, e)
                loss = losses(z, m, y)
                totals[tower] += loss.item()
                (loss / 2).backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        history.append([v / STEPS for v in totals])
        print(mode, epoch + 1, history[-1], flush=True)
    p = BASE / mode
    record = {
        "name": mode,
        "source": source,
        "history": history,
        "weights": checkpoint(net, p),
        "tensor": digest(p / "scratch.pt"),
        "files": {k: digest(Path(k)) for k in FILES},
        "groups": list(map(len, streams)),
        "aux": list(map(len, turns)) if mode == "sequence" else [],
        "graph_norm": net.link.detach().norm().item(),
        "parameters": sum(x.numel() for x in net.parameters()),
    }
    (p / "training.json").write_text(encode(record))


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    stock, info = read("train")
    late = additions()
    tools = trials("train", 12)
    source = {
        "initial": digest(OLD / "joy/scratch.pt"),
        "stock": info,
        "late": stats(late),
        "turns": len(tools),
        "manifest": digest(OUT / "complete.json"),
        "bank": digest(BASE / "train/complete.json"),
    }
    print(source, flush=True)
    for k in sys.argv[1:] or NAMES:
        if k not in NAMES:
            raise ValueError(k)
        train(k, stock, late, tools, source)


if __name__ == "__main__":
    main()
